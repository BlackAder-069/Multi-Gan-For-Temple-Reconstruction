# %%writefile multistorage_inpainting_kaggle.py
# -------------------- Imports --------------------
import os
import argparse
from pathlib import Path
from tqdm import tqdm
import random
import shutil
import subprocess
import csv

import numpy as np
from PIL import Image, ImageFile

# Allow loading truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.utils.data import random_split
from torch.amp import GradScaler, autocast

# Metrics
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr

# lpips
try:
    import lpips
except Exception:
    lpips = None

# -------------------- Utilities --------------------

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_image_tensor(tensor, path):
    grid = tensor.detach().cpu()
    if grid.max() <= 1.0 and grid.min() >= 0.0:
        arr = (grid.numpy() * 255).astype(np.uint8)
    else:
        arr = ((grid.numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))
    Image.fromarray(arr).save(path)


# -------------------- Dataset --------------------
class TempleDataset(Dataset):
    def _init_(self, root_dir, transform=None, size=256):
        self.root_dir = root_dir
        self.transform = transform
        self.size = size
        self.complete_dir = os.path.join(root_dir, "Complete")
        self.damaged_dir = os.path.join(root_dir, "Damaged", "masked_images")
        
        self.complete_images_map = {
            Path(f).stem: f 
            for f in os.listdir(self.complete_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        }
        self.damaged_images_map = {
            Path(f).stem: f 
            for f in os.listdir(self.damaged_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        }
        
        self.pairs = []
        not_found_count = 0
        
        print(f"Building dataset... found {len(self.complete_images_map)} potential complete files.")

        for comp_stem, comp_img_name in self.complete_images_map.items():
            expected_damaged_stem = f"{comp_stem}_masked"
            
            if expected_damaged_stem in self.damaged_images_map:
                damaged_img_name = self.damaged_images_map[expected_damaged_stem]
                self.pairs.append((comp_img_name, damaged_img_name))
            else:
                not_found_count += 1
                if not_found_count <= 10:
                    print(f"  Warning: No match found for {comp_img_name}")
        
        if not_found_count > 10:
            print(f"  ...and {not_found_count - 10} more missing matches.")
            
        print(f"Found {len(self.pairs)} image pairs")
        if not self.pairs:
            raise FileNotFoundError("No image pairs were found. Check paths and naming convention.")
        
    def _len_(self):
        return len(self.pairs)
        
    def _getitem_(self, idx):
        comp_name, damaged_name = self.pairs[idx]
        
        comp_path = os.path.join(self.complete_dir, comp_name)
        damaged_path = os.path.join(self.damaged_dir, damaged_name)
        
        try:
            comp_image = Image.open(comp_path).convert('RGB').resize((self.size, self.size), Image.BICUBIC)
            damaged_image = Image.open(damaged_path).convert('RGB').resize((self.size, self.size), Image.BICUBIC)
        except Exception as e:
            print(f"Error loading images {comp_name}, {damaged_name}: {e}")
            comp_image = Image.new('RGB', (self.size, self.size), color='black')
            damaged_image = Image.new('RGB', (self.size, self.size), color='black')
            
        if self.transform:
            comp_tensor = self.transform(comp_image)
            damaged_tensor = self.transform(damaged_image)
        else:
            to_tensor = transforms.ToTensor()
            comp_tensor = (to_tensor(comp_image) * 2.0) - 1.0
            damaged_tensor = (to_tensor(damaged_image) * 2.0) - 1.0

        # Generate mask
        diff = torch.abs(damaged_tensor - comp_tensor).mean(dim=0)
        mask = (diff > 0.05).float().unsqueeze(0)
        
        # Dilate mask slightly for better blending
        mask = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
        
        # Handle case where mask is empty
        if mask.sum() == 0:
            mask = torch.zeros(1, self.size, self.size)
            mask[:, self.size//4:self.size*3//4, self.size//4:self.size*3//4] = 1.0
            
        return damaged_tensor, comp_tensor, mask


# -------------------- Models --------------------
class UNetBlock(nn.Module):
    def _init_(self, in_ch, out_ch, down=True, act='relu', use_bn=True):
        super()._init_()
        if down:
            layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)]
        else:
            layers = [nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        if act == 'relu':
            layers.append(nn.ReLU(True))
        else:
            layers.append(nn.LeakyReLU(0.2, True))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetGenerator(nn.Module):
    def _init_(self, in_channels=4, out_channels=3, ngf=64):
        super()._init_()
        self.enc1 = UNetBlock(in_channels, ngf, down=True, act='leaky', use_bn=False)
        self.enc2 = UNetBlock(ngf, ngf*2)
        self.enc3 = UNetBlock(ngf*2, ngf*4)
        self.enc4 = UNetBlock(ngf*4, ngf*8)
        self.dec4 = UNetBlock(ngf*8, ngf*4, down=False)
        self.dec3 = UNetBlock(ngf*8, ngf*2, down=False)
        self.dec2 = UNetBlock(ngf*4, ngf, down=False)
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(ngf*2, out_channels, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d4 = self.dec4(e4)
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        out = self.dec1(torch.cat([d2, e1], dim=1))
        return out


class ResnetBlock(nn.Module):
    def _init_(self, dim):
        super()._init_()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, 1, 0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, 1, 0, bias=False),
            nn.InstanceNorm2d(dim)
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def _init_(self, input_nc=3, output_nc=3, ngf=64, n_blocks=6):
        super()._init_()
        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, 7, 1, 0, bias=False),
                 nn.InstanceNorm2d(ngf),
                 nn.ReLU(True)]
        n_down = 2
        mult = 1
        for i in range(n_down):
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, 2, 1, bias=False),
                      nn.InstanceNorm2d(ngf * mult * 2),
                      nn.ReLU(True)]
            mult *= 2
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult)]
        for i in range(n_down):
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), 3, 2, 1, output_padding=1, bias=False),
                      nn.InstanceNorm2d(int(ngf * mult / 2)),
                      nn.ReLU(True)]
            mult = int(mult / 2)
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7, 1, 0), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class GlobalGenerator(nn.Module):
    def _init_(self, input_nc=3, output_nc=3, ngf=64, n_downsample=3, n_residual=6):
        super()._init_()
        model = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7, 1, 0, bias=False), 
                 nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        mult = 1
        for i in range(n_downsample):
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, 2, 1, bias=False), 
                      nn.InstanceNorm2d(ngf * mult * 2), nn.ReLU(True)]
            mult *= 2
        for i in range(n_residual):
            model += [ResnetBlock(ngf * mult)]
        for i in range(n_downsample):
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), 3, 2, 1, output_padding=1, bias=False), 
                      nn.InstanceNorm2d(int(ngf * mult / 2)), nn.ReLU(True)]
            mult = int(mult / 2)
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7, 1, 0), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class GlobalDiscriminator(nn.Module):
    def _init_(self, input_nc=3, ndf=64, n_layers=3):
        super()._init_()
        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw, bias=False), 
                         nn.InstanceNorm2d(nf), nn.LeakyReLU(0.2, True)]
        sequence += [nn.Conv2d(nf, 1, kernel_size=kw, stride=1, padding=padw)]
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)


class LocalDiscriminator(nn.Module):
    def _init_(self, input_nc=3, ndf=64, n_layers=2):
        super()._init_()
        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw, bias=False), 
                         nn.InstanceNorm2d(nf), nn.LeakyReLU(0.2, True)]
        sequence += [nn.Conv2d(nf, 1, kernel_size=kw, stride=1, padding=padw)]
        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)


# -------------------- Losses --------------------
class VGGPerceptualLoss(nn.Module):
    def _init_(self, resize=True):
        super()._init_()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.vgg = vgg.eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.layers = {'3': 'relu1_2', '8': 'relu2_2', '17': 'relu3_4', '26': 'relu4_4'}
        self.resize = resize
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y, use_style=False):
        if x.shape[0] == 0 or y.shape[0] == 0 or x.nelement() == 0 or y.nelement() == 0:
            return torch.tensor(0.0, device=x.device) if not use_style else (torch.tensor(0.0, device=x.device), torch.tensor(0.0, device=x.device))

        x = (x + 1) * 0.5
        y = (y + 1) * 0.5
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        if self.resize:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            y = F.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)
        
        loss_perc, loss_style = 0.0, 0.0
        x_feats, y_feats = x, y
        for name, module in self.vgg.named_children():
            x_feats, y_feats = module(x_feats), module(y_feats)
            if name in self.layers:
                loss_perc += F.l1_loss(x_feats, y_feats)
                if use_style:
                    loss_style += F.l1_loss(self.gram_matrix(x_feats), self.gram_matrix(y_feats))

        return (loss_perc, loss_style) if use_style else loss_perc

    def gram_matrix(self, x):
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w)
        x_gram = torch.bmm(x_flat, x_flat.transpose(1, 2))
        return x_gram / (c * h * w)


# -------------------- Evaluation Metrics --------------------
def compute_psnr(img1, img2):
    return compare_psnr(img1, img2, data_range=255)


def compute_ssim(img1, img2):
    try:
        return compare_ssim(img1, img2, data_range=255, channel_axis=-1)
    except TypeError:
        try:
            return compare_ssim(img1, img2, data_range=255, multichannel=True)
        except Exception:
            return 0.0
    except ValueError:
        return 0.0


def compute_lpips_model(device='cuda'):
    if lpips is None:
        return None
    try:
        return lpips.LPIPS(net='vgg').to(device)
    except Exception as e:
        print(f"Error loading LPIPS model: {e}")
        return None


def compute_lpips(lpips_model, img1_t, img2_t):
    with torch.no_grad():
        return lpips_model(img1_t, img2_t).item()


def compute_fid_cli(path_real, path_fake, device='cuda', val_batch_size=8):
    cmd = ['pytorch-fid', path_real, path_fake, '--device', device, '--batch-size', str(val_batch_size)]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, universal_newlines=True)
        for line in out.splitlines():
            if 'FID' in line:
                return float(line.strip().split()[-1])
    except Exception as e:
        print(f'pytorch-fid failed. Error: {e}')
        if hasattr(e, 'output'):
            print(e.output)
    return None


# -------------------- Training helpers --------------------
def save_checkpoint(state, checkpoint_dir, name):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, name)
    torch.save(state, path)


def sample_and_save(epoch, G1, G2, G3, val_loader, device, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    G1.eval()
    G2.eval()
    G3.eval()
    with torch.no_grad():
        for i, (idmg, igt, mask) in enumerate(val_loader):
            if i >= 4:
                break
            idmg, igt, mask = idmg.to(device), igt.to(device), mask.to(device)
            
            with autocast('cuda'):
                inp = torch.cat([idmg, mask], dim=1)
                g1_out = G1(inp)
                g2_out = G2(g1_out)
                g3_out = G3(g2_out)
            
            g3_comp = (1 - mask) * idmg + mask * g3_out
            for j in range(idmg.size(0)):
                concat = torch.cat([idmg[j], g3_comp[j], igt[j]], dim=2)
                save_image_tensor(concat, os.path.join(out_dir, f'epoch{epoch}sample{i}{j}.png'))
    G1.train()
    G2.train()
    G3.train()


def get_local_patch(image, mask):
    b, _, h, w = mask.shape
    local_patches = []
    for i in range(b):
        mask_coords = torch.where(mask[i, 0] > 0)
        if mask_coords[0].shape[0] > 0:
            y_min, y_max = mask_coords[0].min(), mask_coords[0].max()
            x_min, x_max = mask_coords[1].min(), mask_coords[1].max()
            patch = image[i:i+1, :, y_min:y_max+1, x_min:x_max+1]
            patch = F.interpolate(patch, size=(128, 128), mode='bilinear', align_corners=False)
            local_patches.append(patch)
        else:
            local_patches.append(torch.zeros(1, 3, 128, 128, device=image.device))
    return torch.cat(local_patches, dim=0)


def compute_adv_loss(pred, target_is_real, adv_criterion):
    target_tensor = torch.tensor(1.0 if target_is_real else 0.0, device=pred.device)
    target_tensor = target_tensor.expand_as(pred)
    return adv_criterion(pred, target_tensor)


# -------------------- Main training routine --------------------
def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    seed_everything(args.seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3)
    ])

    try:
        full_dataset = TempleDataset(args.data_dir, transform=transform, size=args.size)
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return

    if len(full_dataset) == 0:
        return
        
    val_split = 0.2
    val_size = max(2, int(len(full_dataset) * val_split))
    train_size = len(full_dataset) - val_size

    if train_size < 1:
        print(f"Warning: Dataset size ({len(full_dataset)}) too small. Using all data for train/val.")
        train_ds, val_ds = full_dataset, full_dataset
        val_size = len(full_dataset)
    else:
        print(f"Splitting data: {train_size} train, {val_size} val")
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size],
                                      generator=torch.Generator().manual_seed(args.seed))
    
    num_workers = 4
    print(f"Using {num_workers} workers for DataLoader")
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, 
                           num_workers=num_workers, pin_memory=True)
    num_val_images = len(val_ds)

    # Models
    G1 = UNetGenerator(in_channels=4).to(device)
    G2 = ResnetGenerator().to(device)
    G3 = GlobalGenerator().to(device)
    D_global = GlobalDiscriminator().to(device)
    D_local = LocalDiscriminator().to(device)

    # Optimizers
    optG1 = torch.optim.Adam(G1.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optG2 = torch.optim.Adam(G2.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optG3 = torch.optim.Adam(G3.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD_global = torch.optim.Adam(D_global.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD_local = torch.optim.Adam(D_local.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optG_all = torch.optim.Adam(list(G1.parameters()) + list(G2.parameters()) + list(G3.parameters()), 
                                lr=args.lr, betas=(0.5, 0.999))

    # GradScalers for AMP
    scaler_G = GradScaler('cuda')
    scaler_D = GradScaler('cuda')

    # Losses
    l1 = nn.L1Loss()
    adv_criterion = nn.MSELoss()
    vgg_loss_fn = VGGPerceptualLoss().to(device)
    lpips_model = compute_lpips_model(device) if args.compute_lpips else None

    # Directories
    ckpt_dir = os.path.join(args.output_dir, 'checkpoints')
    samples_dir = os.path.join(args.output_dir, 'samples')
    fid_tmp_real = os.path.join(args.output_dir, 'fid_real')
    fid_tmp_fake = os.path.join(args.output_dir, 'fid_fake')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    
    # CSV Logging
    log_file = os.path.join(args.output_dir, 'training_log.csv')
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage', 'epoch', 'G_Loss_Total', 'D_Loss_Total', 'PSNR', 'SSIM', 'LPIPS', 'FID'])

    # Training Stages
    stages = [
        ("G1 Pretrain", args.epochs_g1, [G1], [optG1]),
        ("G2 Pretrain", args.epochs_g2, [G2], [optG2], [D_global, D_local], [optD_global, optD_local]),
        ("G3 Pretrain", args.epochs_g3, [G3], [optG3], [D_global, D_local], [optD_global, optD_local]),
        ("Joint Fine-tune", args.epochs_ft, [G1, G2, G3], [optG_all], [D_global, D_local], [optD_global, optD_local])
    ]
    
    best_psnr = 0.0
    global_epoch = 0

    for stage_name, num_epochs, Gs, G_opts, *Ds_info in stages:
        Ds = Ds_info[0] if Ds_info else []
        D_opts = Ds_info[1] if Ds_info else []
        is_joint = stage_name == "Joint Fine-tune"
        
        print(f"\n--- Starting {stage_name} for {num_epochs} epochs ---")

        for epoch in range(num_epochs):
            global_epoch += 1
            pbar_desc = f"{stage_name.split()[0]} Epoch {epoch}"
            pbar = tqdm(train_loader, desc=pbar_desc)
            
            for G in [G1, G2, G3]:
                G.train()
            for D in [D_global, D_local]:
                D.train()
            
            epoch_g_loss = 0.0
            epoch_d_loss = 0.0

            for i, (idmg, igt, mask) in enumerate(pbar):
                idmg, igt, mask = idmg.to(device), igt.to(device), mask.to(device)
                inp = torch.cat([idmg, mask], dim=1)

                # Discriminator Update
                if Ds:
                    for optD in D_opts:
                        optD.zero_grad()
                    
                    with autocast('cuda'):
                        g1_out_d = G1(inp).detach()
                        g2_out_d = G2(g1_out_d).detach()
                        g3_out_d = G3(g2_out_d).detach()
                        final_out_d = g3_out_d
                        final_comp_d = (1 - mask) * idmg + mask * final_out_d
                        
                        pred_real_global = D_global(igt)
                        pred_fake_global = D_global(final_comp_d)
                        loss_D_global = compute_adv_loss(pred_real_global, True, adv_criterion) + \
                                        compute_adv_loss(pred_fake_global, False, adv_criterion)

                        local_real = get_local_patch(igt, mask)
                        local_fake = get_local_patch(final_comp_d, mask)
                        pred_real_local = D_local(local_real)
                        pred_fake_local = D_local(local_fake)
                        loss_D_local = compute_adv_loss(pred_real_local, True, adv_criterion) + \
                                       compute_adv_loss(pred_fake_local, False, adv_criterion)

                        loss_D = (loss_D_global + loss_D_local) * 0.5
                    
                    scaler_D.scale(loss_D).backward()
                    for optD in D_opts:
                        scaler_D.step(optD)
                    scaler_D.update()
                    epoch_d_loss += loss_D.item()

                # Generator Update
                for optG in G_opts:
                    optG.zero_grad()
                
                with autocast('cuda'):
                    g1_out = G1(inp) if (G1 in Gs or is_joint) else G1(inp).detach()
                    g2_out = G2(g1_out) if (G2 in Gs or is_joint) else G2(g1_out).detach()
                    g3_out = G3(g2_out) if (G3 in Gs or is_joint) else G3(g2_out).detach()
                    final_out = g3_out
                    final_comp = (1 - mask) * idmg + mask * final_out
                    
                    loss_G_total = 0.0

                    # Adversarial Loss
                    if Ds:
                        pred_fake_global = D_global(final_comp)
                        pred_fake_local = D_local(get_local_patch(final_comp, mask))
                        loss_G_adv = (compute_adv_loss(pred_fake_global, True, adv_criterion) + \
                                      compute_adv_loss(pred_fake_local, True, adv_criterion)) * args.lambda_adv
                        loss_G_total += loss_G_adv

                    # Reconstruction / Perceptual / Style Losses
                    if G1 in Gs or is_joint:
                        loss_rec1 = l1(mask * g1_out, mask * igt) * args.lambda_rec
                        loss_perc1 = vgg_loss_fn(mask * g1_out, mask * igt) * args.lambda_perc
                        loss_G_total += loss_rec1 + loss_perc1
                    
                    if G2 in Gs or is_joint:
                        loss_rec2 = l1(mask * g2_out, mask * igt) * args.lambda_rec
                        loss_perc2, loss_style2 = vgg_loss_fn(mask * g2_out, mask * igt, use_style=True)
                        loss_G_total += loss_rec2 + (loss_perc2 * args.lambda_perc) + (loss_style2 * args.lambda_style)

                    if G3 in Gs or is_joint:
                        loss_rec3 = l1(mask * final_out, mask * igt) * args.lambda_rec
                        loss_perc3, loss_style3 = vgg_loss_fn(mask * final_out, mask * igt, use_style=True)
                        loss_G_total += loss_rec3 + (loss_perc3 * args.lambda_perc) + (loss_style3 * args.lambda_style)
                
                scaler_G.scale(loss_G_total).backward()
                for optG in G_opts:
                    scaler_G.step(optG)
                scaler_G.update()
                
                epoch_g_loss += loss_G_total.item()
                
                pbar_stats = f'G_Loss {loss_G_total.item():.4f}'
                if Ds:
                    pbar_stats += f' D_Loss {loss_D.item():.4f}'
                pbar.set_description(f"{pbar_desc} {pbar_stats}")
            
            avg_g_loss = epoch_g_loss / len(train_loader)
            avg_d_loss = epoch_d_loss / len(train_loader) if Ds else 0.0

            # End of Epoch - Validation
            if is_joint and (epoch % args.val_every == 0 or epoch == num_epochs - 1):
                sample_and_save(global_epoch, G1, G2, G3, val_loader, device, 
                              os.path.join(samples_dir, f'ft_stage_epoch{epoch}'))

                print(f"Running validation for FT epoch {epoch}...")
                shutil.rmtree(fid_tmp_real, ignore_errors=True)
                shutil.rmtree(fid_tmp_fake, ignore_errors=True)
                os.makedirs(fid_tmp_real, exist_ok=True)
                os.makedirs(fid_tmp_fake, exist_ok=True)
                
                G1.eval()
                G2.eval()
                G3.eval()
                lpips_vals, psnr_vals, ssim_vals = [], [], []
                
                with torch.no_grad():
                    for i, (idmg, igt, mask) in enumerate(tqdm(val_loader, desc="Validation")):
                        idmg, igt, mask = idmg.to(device), igt.to(device), mask.to(device)
                        
                        with autocast('cuda'):
                            g1_out = G1(torch.cat([idmg, mask], dim=1))
                            g2_out = G2(g1_out)
                            g3_out = G3(g2_out)
                        
                        g3_comp = (1 - mask) * idmg + mask * g3_out
                        
                        for j in range(g3_comp.shape[0]):
                            pred_t, real_t = g3_comp[j], igt[j]
                            pred_np = ((pred_t.cpu().numpy()*0.5+0.5).clip(0, 1)*255).transpose(1, 2, 0).astype(np.uint8)
                            real_np = ((real_t.cpu().numpy()*0.5+0.5).clip(0, 1)*255).transpose(1, 2, 0).astype(np.uint8)
                            
                            img_idx = i * args.val_batch_size + j
                            Image.fromarray(real_np).save(os.path.join(fid_tmp_real, f'{img_idx}.png'))
                            Image.fromarray(pred_np).save(os.path.join(fid_tmp_fake, f'{img_idx}.png'))
                            
                            if lpips_model is not None:
                                lpips_vals.append(compute_lpips(lpips_model, pred_t.unsqueeze(0), real_t.unsqueeze(0)))
                            psnr_vals.append(compute_psnr(pred_np, real_np))
                            ssim_vals.append(compute_ssim(pred_np, real_np))
                
                # FID Calculation
                fid_val = None
                if num_val_images >= 2:
                    fid_batch = min(num_val_images, 32)
                    fid_val = compute_fid_cli(fid_tmp_real, fid_tmp_fake, device=device, val_batch_size=fid_batch)
                
                mean_lpips = np.mean(lpips_vals) if lpips_vals else 0.0
                mean_psnr = np.mean(psnr_vals) if psnr_vals else 0.0
                mean_ssim = np.mean(ssim_vals) if ssim_vals else 0.0
                
                print(f'FT Epoch {epoch} VAL -> FID: {fid_val}, LPIPS: {mean_lpips:.4f}, PSNR: {mean_psnr:.4f}, SSIM: {mean_ssim:.4f}')
                
                # Write to CSV log
                with open(log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([stage_name, epoch, avg_g_loss, avg_d_loss, mean_psnr, mean_ssim, mean_lpips, fid_val if fid_val else "N/A"])
                
                # Checkpoint Saving
                state_dict = {
                    'G1': G1.state_dict(), 'G2': G2.state_dict(), 'G3': G3.state_dict(),
                    'D_global': D_global.state_dict(), 'D_local': D_local.state_dict(),
                    'optG_all': optG_all.state_dict(), 'optD_global': optD_global.state_dict(), 
                    'optD_local': optD_local.state_dict(),
                    'epoch': global_epoch, 'best_psnr': best_psnr
                }
                save_checkpoint(state_dict, ckpt_dir, 'latest_model.pth')
                if mean_psnr > best_psnr:
                    best_psnr = mean_psnr
                    state_dict['best_psnr'] = best_psnr
                    print(f"New best PSNR: {best_psnr:.4f}. Saving best_model.pth...")
                    save_checkpoint(state_dict, ckpt_dir, 'best_model.pth')
            
            elif is_joint:
                print(f"FT Epoch {epoch} TRAIN -> G_Loss: {avg_g_loss:.4f}, D_Loss: {avg_d_loss:.4f}")
                with open(log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([stage_name, epoch, avg_g_loss, avg_d_loss, "N/A", "N/A", "N/A", "N/A"])
            else:
                print(f"{stage_name} Epoch {epoch} TRAIN -> G_Loss: {avg_g_loss:.4f}, D_Loss: {avg_d_loss:.4f}")
                with open(log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([stage_name, epoch, avg_g_loss, avg_d_loss, "N/A", "N/A", "N/A", "N/A"])

    print('Training complete.')


# -------------------- Argument parser --------------------
if _name_ == '_main_':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs_g1', type=int, default=2)
    parser.add_argument('--epochs_g2', type=int, default=3)
    parser.add_argument('--epochs_g3', type=int, default=3)
    parser.add_argument('--epochs_ft', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compute_lpips', action='store_true', default=True)
    parser.add_argument('--lambda_rec', type=float, default=10.0)
    parser.add_argument('--lambda_perc', type=float, default=1.0)
    parser.add_argument('--lambda_style', type=float, default=250.0)
    parser.add_argument('--lambda_adv', type=float, default=0.1)
    parser.add_argument('--val_every', type=int, default=5, help='Run validation every N epochs during fine-tuning')

    args = parser.parse_args(args=[
        '--data_dir', '/kaggle/input/optimized-dataset/Optimized_dataset',
        '--epochs_g1', '2',
        '--epochs_g2', '3',
        '--epochs_g3', '3',
        '--epochs_ft', '20',
        '--batch_size', '8',
        '--val_batch_size', '8',
        '--val_every', '5',
        '--output_dir', '/kaggle/working/inpainting_output_final_3gen'
    ])
    
    if not os.path.exists(args.data_dir):
        print(f"FATAL ERROR: data_dir path does not exist: {args.data_dir}")
        print("Please check the '--data_dir' argument at the bottom of the script.")
    else:
        train(args)
