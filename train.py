import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
import os
import wandb

# Import der eigenen Module
import config
from dataset import load_multi_subjects, HCPPatchDataset, release_subject_memmap_pages
from utils import plot_training_loss

def log_cgroup_memory(tag):
    try:
        with open("/proc/self/cgroup") as f:
            cg_rel = next(
                line.split(":", 2)[2].strip()
                for line in f
                if line.startswith("0::")
            )

        cg_path = os.path.join(
            "/sys/fs/cgroup",
            cg_rel.lstrip("/")
        )

        stats = {}

        with open(os.path.join(cg_path, "memory.stat")) as f:
            for line in f:
                key, value = line.split()
                stats[key] = int(value)

        with open(os.path.join(cg_path, "memory.current")) as f:
            current = int(f.read())

        with open(os.path.join(cg_path, "memory.peak")) as f:
            peak = int(f.read())

        gib = 1024 ** 3

        print(
            f"[RAM] {tag} | "
            f"Current: {current/gib:.2f} GiB | "
            f"Peak: {peak/gib:.2f} GiB | "
            f"Anon: {stats.get('anon', 0)/gib:.2f} GiB | "
            f"File: {stats.get('file', 0)/gib:.2f} GiB | "
            f"Inactive file: {stats.get('inactive_file', 0)/gib:.2f} GiB | "
            f"Active file: {stats.get('active_file', 0)/gib:.2f} GiB",
            flush=True
        )

    except Exception as e:
        print(f"[RAM] Messung fehlgeschlagen: {e}", flush=True)
# ==========================================
# 1. BAUSTEINE FÜR MODEL A 
# ==========================================

class DegradationLayer(nn.Module):
    def __init__(self, sigma=0.8, downscale_factor=2):
        super().__init__()
        self.downscale_factor = downscale_factor
        
        # Erstelle einen 3D-Gauss-Kernel passend zu scipy.ndimage.gaussian_filter
        kernel_size = int(2 * np.ceil(2 * sigma) + 1) # meist 5x5x5 bei sigma=0.8
        coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        
        # 3D-Kernel bauen: [1, 1, K, K, K]
        kernel_3d = g[:, None, None] * g[None, :, None] * g[None, None, :]
        kernel_3d = kernel_3d.unsqueeze(0).unsqueeze(0)
        self.register_buffer("kernel", kernel_3d)
        self.padding = kernel_size // 2

    def forward(self, hr_batch):
        # hr_batch: [B, 1, D, H, W]
        blurred = F.conv3d(hr_batch, self.kernel, padding=self.padding)
        # Subsampling durch Slicing
        lr_batch = blurred[:, :, ::self.downscale_factor, ::self.downscale_factor, ::self.downscale_factor]
        return lr_batch

class ResBlock3D(nn.Module):
    """Residual Block mit 3x3x3 Conv, SiLU, ohne Normalisierung."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.silu = nn.SiLU()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return x + self.conv2(self.silu(self.conv1(x)))

class MetadataMLP(nn.Module):
    """
    2-Layer MLP (Hidden 64) für die Modulation (FiLM).
    beta und gamma skalieren und verschieben die Bildmerkmale physikalisch ("drehen" des Bildes auf das Target). 
    """
    def __init__(self, meta_dim, feature_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.SiLU(),
            nn.Linear(64, feature_channels * 2) 
        )

    def forward(self, metadata):
        out = self.mlp(metadata)
        gamma, beta = out.chunk(2, dim=-1)
        return gamma.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), \
               beta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)


# ==========================================
# 2. MODEL A ARCHITEKTUR
# ==========================================

class ModelA_FlexibleSR(nn.Module): # schaue nach, was best practice / standard ist, benutze auch vortrainierten encoder
    def __init__(self, meta_dim=14, use_skip_film=True):
        super().__init__()
        self.use_skip_film = use_skip_film
        if self.use_skip_film:
            self.meta_mlp1 = MetadataMLP(meta_dim, 16)
            self.mod_conv1 = nn.Conv3d(16, 16, kernel_size=1)

            self.meta_mlp2 = MetadataMLP(meta_dim, 32)
            self.mod_conv2 = nn.Conv3d(32, 32, kernel_size=1)

        # --- Encoder ---
        self.init_conv = nn.Conv3d(1, 16, kernel_size=3, padding=1)  # in_channels=1 statt 35 getrennte Eingangskanäle => weight sharing über alle Eingabemessungen und Kontraste
        self.enc1 = nn.Sequential(ResBlock3D(16), ResBlock3D(16))
        
        self.down1 = nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResBlock3D(32), ResBlock3D(32))
        
        self.down2 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.enc3 = nn.Sequential(ResBlock3D(64), ResBlock3D(64))
        
        # --- Metadata Modulation (FiLM) ---

        self.mod_conv1x1 = nn.Conv3d(64, 64, kernel_size=1)
        self.meta_mlp = MetadataMLP(meta_dim, feature_channels=64)
        self.mod_silu = nn.SiLU()

        # Bottleneck-Fusion für u_j_avg (64) + b0_feat_3 (64) = 128 -> 64
        self.bottleneck_fuse = nn.Conv3d(128, 64, kernel_size=1)

        # --- Decoder ---
        # Stufe 16^3: 64 (von unten) + 32 (b0 Skala 2) + 32 (DWI Skip Skala 2) = 128
        self.dec2_conv = nn.Conv3d(128, 32, kernel_size=3, padding=1)
        self.dec2 = nn.Sequential(ResBlock3D(32), ResBlock3D(32))
        
        # Stufe 32^3: 32 (von unten) + 16 (b0 Skala 1) + 16 (DWI Skip Skala 1) = 64
        self.dec1_conv = nn.Conv3d(64, 16, kernel_size=3, padding=1)
        self.dec1 = nn.Sequential(ResBlock3D(16), ResBlock3D(16))

        # --- Upsampling Head, um von LR zu HR zu kommen ---
        self.head_conv = nn.Sequential(
            nn.Conv3d(16, 8, kernel_size=3, padding=1), # 3x3x3 convolution (16 -> 8 channels)
            nn.SiLU(),
            nn.Conv3d(8, 1, kernel_size=3, padding=1)   # final 3x3x3 output convolution (8 -> 1 channel)
        )

    def upsample_trilinear(self, x):
        return F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)

    def masked_average(self, features, valid_mask):
        """
        features:   [B, N, C, D, H, W]
        valid_mask: [B, N] (True für echte Bilder, False für Padding)
        Berechnet Durchschnitt der Features und ignoriert Padding (Nullen).
        Nötig, um Signalstärke im Netzwerk konstant zu halten (bei versch. Anzahl an Richtungen).
        Fasse beliebig viele Input-Richtungen zu einem einzigen Feature-Tensor für den Decoder. 
        Masked_average addiert helles und dunkles Signal und teilt durch 2 -> U-Net erhält nur noch ein diffuses, ungerichtetes Grau.
        Das Netzwerk "vergisst", aus welcher Richtung das Signal ursprünglich kam, und erzeugt künstlich ein isotropes Signal ohne starke Richtungsabhängigkeit.
        """
        # Forme Maske um für Broadcasting: [B, N, 1, 1, 1, 1]
        mask_expanded = valid_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).float()
        
        # Nulle alle Padding-Features aus
        masked_features = features * mask_expanded
        
        # Summiere über die N-Dimension (die Measurement-Achse)
        feature_sum = masked_features.sum(dim=1) # [B, C, D, H, W]
        
        # Zähle die echten Bilder pro Batch: [B, 1, 1, 1, 1]
        valid_counts = valid_mask.sum(dim=1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).float()
        
        # Vermeide Division durch 0
        valid_counts = torch.clamp(valid_counts, min=1.0)
        
        return feature_sum / valid_counts

    def forward(self, x_dwi, x_b0, meta_ij, valid_mask_dwi, valid_mask_b0):
        """
        x_dwi:      [B, N_max=35, 1, D, H, W]
        x_b0:       [B, 1, 1, D, H, W]
        meta_ij:    [B, N_max=35, 14]  
        valid_mask: [B, N_max=35].
        meta_ij ist ein 14-dimensionaler Vektor pro Input-Bild,
        der den b-Wert und die Gradientenrichtung ($gg^T$) der Eingabemessung i (Indizes 0–6)
        sowie den b-Wert und die Gradientenrichtung der gesuchten Zielmessung j (Indizes 7–13) enthält.
        """
        B, N_max, _, D, H, W = x_dwi.shape
        B_b0, N_b0 = x_b0.shape[0], x_b0.shape[1]
        
        # --- 1. b0 Encoding ---
        x_b0_flat = x_b0.view(B_b0 * N_b0, 1, D, H, W)
        b0_e1 = self.enc1(self.init_conv(x_b0_flat))
        b0_e2 = self.enc2(self.down1(b0_e1))
        b0_e3 = self.enc3(self.down2(b0_e2))
        
        # Für b0
        b0_feat_1 = self.masked_average(b0_e1.view(B_b0, N_b0, 16, D, H, W), valid_mask_b0)
        b0_feat_2 = self.masked_average(b0_e2.view(B_b0, N_b0, 32, D//2, H//2, W//2), valid_mask_b0)
        b0_feat_3 = self.masked_average(b0_e3.view(B_b0, N_b0, 64, D//4, H//4, W//4), valid_mask_b0)

        # --- 2. DWI Encoding ---
        x_dwi_flat = x_dwi.view(B * N_max, 1, D, H, W)
        e1 = self.enc1(self.init_conv(x_dwi_flat))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2)) 

        # --- 3. Modulation (Der FiLM-Schritt) ---
        # FiLM (Feature-wise Linear Modulation) passt die Feature-Maps eines CNNs kanalweise anhand von Zusatzinformationen (meta_ij) an
        meta_flat = meta_ij.view(B * N_max, -1) # [B*35, 14]
        gamma, beta = self.meta_mlp(meta_flat) 
        
        F_i_conv = self.mod_conv1x1(e3)
        u_ij = self.mod_silu((1 + gamma) * F_i_conv + beta)   # modulation 
        
        # Masked Averaging
        u_ij_reshaped = u_ij.view(B, N_max, 64, D//4, H//4, W//4)
        u_j_avg = self.masked_average(u_ij_reshaped, valid_mask_dwi)

        # Bottleneck b0-Fusion auf LR/4 Ebene
        u_fused = self.bottleneck_fuse(torch.cat([u_j_avg, b0_feat_3], dim=1))
        
        # Skip-Connections mit Masked Averaging mitteln
        if self.use_skip_film:
            gamma1, beta1 = self.meta_mlp1(meta_flat)
            gamma2, beta2 = self.meta_mlp2(meta_flat)
            u1_ij = self.mod_silu((1 + gamma1) * self.mod_conv1(e1) + beta1)
            u2_ij = self.mod_silu((1 + gamma2) * self.mod_conv2(e2) + beta2)
            skip1 = self.masked_average(u1_ij.view(B, N_max, 16, D, H, W), valid_mask_dwi)
            skip2 = self.masked_average(u2_ij.view(B, N_max, 32, D//2, H//2, W//2), valid_mask_dwi)
        else:
            skip1 = self.masked_average(e1.view(B, N_max, 16, D, H, W), valid_mask_dwi)
            skip2 = self.masked_average(e2.view(B, N_max, 32, D//2, H//2, W//2), valid_mask_dwi)

        # --- 4. Decoder & b0-Fusion ---
        # --- 16^3 Stage ---
        d2 = self.upsample_trilinear(u_fused)           # Upsampled features (8^3 -> 16^3)
        d2 = torch.cat([d2, b0_feat_2, skip2], dim=1)   # concat (64 + 32 + 32 = 128 Kanäle)
        d2 = self.dec2(self.dec2_conv(d2))              # 3x3x3-Conv (128 -> 32) + 2x ResBlock3D
        
        # --- 32^3 Stage ---
        d1 = self.upsample_trilinear(d2)                # Upsampled features (16^3 -> 32^3)
        d1 = torch.cat([d1, b0_feat_1, skip1], dim=1)   # concat (32 + 16 + 16 = 64 Kanäle)
        d1 = self.dec1(self.dec1_conv(d1))              # 3x3x3-Conv (64 -> 16) + 2x ResBlock3D

        # --- 5. Upsampling Head ---
        out = self.upsample_trilinear(d1)
        out = self.head_conv(out)
        
        return out


class Masked3DSSIMAndL1Loss(nn.Module):
    """
    Berechnet einen maskierten 3D-SSIM Loss (optional kombiniert mit Masked L1 Loss).
    alpha = 1.0 -> Reiner 3D-SSIM Loss
    alpha = 0.0 -> Reiner L1 Loss (MAE)
    alpha = 0.5 -> 50% SSIM + 50% L1 (Guter Kompromiss für scharfe Kanten + quantitative Treue)
    SSIM: Messung der Ähnlichkeit zwischen zwei Bildern über Mittelwerte und Varianzen. Hohe Frequenzen (Kanten, Gewebeübergänge) bleiben. 
    Bei Standard-Packages wie piq oder pytorch-mssim scheint es Probleme mit 3D-Volumina oder hr_mask zu geben.
    """
    def __init__(self, window_size=7, sigma=1.5, data_range=1.0, alpha=0.5):
        super().__init__()
        self.window_size = window_size
        self.padding = window_size // 2
        self.C1 = (0.01 * data_range) ** 2
        self.C2 = (0.03 * data_range) ** 2
        self.alpha = alpha
        
        # 3D Gauß-Kernel
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        kernel_3d = g[:, None, None] * g[None, :, None] * g[None, None, :]
        kernel_3d = kernel_3d.unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, K, K, K]
        self.register_buffer("window", kernel_3d)  # fester Filter, der automatisch auf die GPU geschoben wird

    def forward(self, pred, target, mask):
        """
        pred:   [B, C, D, H, W]
        target: [B, C, D, H, W]
        mask:   [B, 1, D, H, W]
        """
        # Für numerische Stabilität bei Mixed Precision (AMP) in float32 rechnen
        pred_f = pred.float()
        target_f = target.float()
        mask_f = mask.float()
        
        C = pred_f.shape[1]
        window = self.window.expand(C, 1, -1, -1, -1).to(pred_f.dtype)

        # Lokale Mittelwerte (Luminanz)
        mu1 = F.conv3d(pred_f, window, padding=self.padding, groups=C)
        mu2 = F.conv3d(target_f, window, padding=self.padding, groups=C)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        # Lokale Varianzen und Kovarianz (Kontrast & Struktur)
        # clamp(min=0) verhindert negative Varianzen durch numerische Ungenauigkeiten
        sigma1_sq = torch.clamp(
            F.conv3d(pred_f * pred_f, window, padding=self.padding, groups=C) - mu1_sq, min=0.0
        )
        sigma2_sq = torch.clamp(
            F.conv3d(target_f * target_f, window, padding=self.padding, groups=C) - mu2_sq, min=0.0
        )
        sigma12 = F.conv3d(pred_f * target_f, window, padding=self.padding, groups=C) - mu1_mu2

        # Voxel-weise SSIM-Map berechnen
        ssim_num = (2.0 * mu1_mu2 + self.C1) * (2.0 * sigma12 + self.C2)
        ssim_den = (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)
        ssim_map = ssim_num / (ssim_den + 1e-8)

        # SSIM liegt bei [-1, 1] (1 = identisch). Als Loss wollen wir (1 - SSIM) minimieren:
        ssim_loss_map = 1.0 - ssim_map

        # Maskierung auf Gehirn-Voxel
        denom = mask_f.sum() * C + 1e-8
        masked_ssim_loss = (ssim_loss_map * mask_f).sum() / denom  # Zuerst 3D-SSIM-Map auf unmaskiertem Patch berechnen und dann erst Maske anwenden.

        if self.alpha >= 1.0:
            return masked_ssim_loss

        # Optionaler L1-Anteil
        l1_loss_map = torch.abs(pred_f - target_f)
        masked_l1_loss = (l1_loss_map * mask_f).sum() / denom

        return self.alpha * masked_ssim_loss + (1.0 - self.alpha) * masked_l1_loss


def validate(
    model,
    val_loader,
    criterion,
    device,
    use_amp=False,
    weight_b0=1.0,
    weight_dwi=1.0,
    b0_threshold=100
):
    """
    Validation mit getrenntem b0- und DWI-SR-Loss.

    Der gesamte Validation SR Loss wird mit denselben
    Gewichten wie im Training berechnet.

    Rückgabe:
        sr_loss:       Gewichteter Gesamt-SR-Loss
        b0_sr_loss:    Ungewichteter b0-Loss
        dwi_sr_loss:   Ungewichteter DWI-Loss
    """

    model.eval()

    val_sr_loss_sum = 0.0
    val_b0_loss_sum = 0.0
    val_dwi_loss_sum = 0.0

    num_batches = 0
    num_b0_batches = 0
    num_dwi_batches = 0

    with torch.no_grad():

        for batch_data in val_loader:

            x_b0, x_dwi_padded, meta_padded, valid_mask_dwi, valid_mask_b0, hr_target, hr_mask = batch_data

            # Tensoren auf GPU / CPU verschieben
            x_b0 = x_b0.to(device)
            x_dwi_padded = x_dwi_padded.to(device)
            meta_padded = meta_padded.to(device)
            valid_mask_dwi = valid_mask_dwi.to(device)
            valid_mask_b0 = valid_mask_b0.to(device)
            hr_target = hr_target.to(device)
            hr_mask = hr_mask.to(device)

            if hr_mask.ndim == 4:
                hr_mask = hr_mask.unsqueeze(1)

            # --------------------------------------
            # b0- und DWI-Targets unterscheiden
            # --------------------------------------

            target_bvals = meta_padded[:, 0, 7] * 3000.0

            is_b0 = target_bvals < b0_threshold
            is_dwi = ~is_b0

            # --------------------------------------
            # Forward Pass und Loss-Berechnung
            # --------------------------------------

            with torch.amp.autocast(
                device_type=device.type,
                enabled=use_amp
            ):

                sr_out = model(
                    x_dwi_padded,
                    x_b0,
                    meta_padded,
                    valid_mask_dwi,
                    valid_mask_b0
                )

                # Gewichteter Gesamt-SR-Loss
                loss_sr = torch.tensor(0.0, device=device)

                # Separater b0-Loss
                if is_b0.any():

                    loss_b0 = criterion(
                        sr_out[is_b0],
                        hr_target[is_b0],
                        hr_mask[is_b0]
                    )

                    loss_sr += weight_b0 * loss_b0

                    val_b0_loss_sum += loss_b0.item()
                    num_b0_batches += 1

                # Separater DWI-Loss
                if is_dwi.any():

                    loss_dwi = criterion(
                        sr_out[is_dwi],
                        hr_target[is_dwi],
                        hr_mask[is_dwi]
                    )

                    loss_sr += weight_dwi * loss_dwi

                    val_dwi_loss_sum += loss_dwi.item()
                    num_dwi_batches += 1

            # Gewichteten Gesamt-Loss akkumulieren
            val_sr_loss_sum += loss_sr.item()
            num_batches += 1

    # --------------------------------------
    # Durchschnittswerte berechnen
    # --------------------------------------

    avg_val_sr_loss = val_sr_loss_sum / num_batches

    avg_val_b0_loss = (
        val_b0_loss_sum / num_b0_batches
        if num_b0_batches > 0 else float("nan")
    )

    avg_val_dwi_loss = (
        val_dwi_loss_sum / num_dwi_batches
        if num_dwi_batches > 0 else float("nan")
    )

    return {
        "sr_loss": avg_val_sr_loss,
        "b0_sr_loss": avg_val_b0_loss,
        "dwi_sr_loss": avg_val_dwi_loss
    }


def save_checkpoint(
    path,
    epoch,
    global_step,
    model,
    optimizer,
    scaler,
    criterion,
    best_val_loss,
    epochs_without_improvement,
    train_loss_history,
    val_loss_history,
):
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        # AMP-Scaler kann bei CPU-Training None sein
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,

        # Zustand der Loss-Funktion
        "criterion_alpha": criterion.alpha,

        # Early Stopping
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,

        # Verlauf für die Plots
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
    }

    # Erst temporär schreiben, dann atomar ersetzen
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def traced_batches(loader):
    iterator = iter(loader)
    batch_idx = 0

    while True:
        print(
            f"[DATA] Fordere Batch {batch_idx} an...",
            flush=True
        )

        try:
            batch = next(iterator)

        except StopIteration:
            break

        print(
            f"[DATA] Batch {batch_idx} erfolgreich geladen.",
            flush=True
        )

        yield batch_idx, batch
        batch_idx += 1



# ==========================================
# 3. TRAINING LOOP
# ==========================================

def main():
    # Reproduzierbarkeit sicherstellen
    # np.random.seed(20260831)
    # torch.manual_seed(20260831)
    os.makedirs("Figures", exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        total_mem = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(f"\nNutze Gerät: {device} ({gpu_name} | {total_mem:.1f} GB VRAM)")
    else:
        print(f"\nNutze Gerät: CPU")
        
    
    print("Lade Trainings-Probanden...")
    train_cache = load_multi_subjects(
        config.TRAIN_NIFTI_FILES, config.TRAIN_BVAL_FILES, 
        config.TRAIN_BVEC_FILES, config.TRAIN_MASK_FILES, 
        config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B
    )
    train_cache[0]['sampler'].sample(plot=True)
    
    print("\nLade Validierungs-Probanden...")
    val_cache = load_multi_subjects(
        config.VAL_NIFTI_FILES, config.VAL_BVAL_FILES, 
        config.VAL_BVEC_FILES, config.VAL_MASK_FILES, 
        config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B
    )
    
    # PyTorch Datasets initialisieren
    train_dataset = HCPPatchDataset(
        subjects_cache=train_cache,
        num_patches_per_epoch=config.NUM_PATCHES_PER_EPOCH, 
        patch_size=config.PATCH_SIZE,
        downscale_factor=config.DOWNSCALE_FACTOR,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=False
    )
    
    val_dataset = HCPPatchDataset(
        subjects_cache=val_cache,
        num_patches_per_epoch=getattr(config, 'NUM_VAL_PATCHES', 25), 
        patch_size=config.PATCH_SIZE,
        downscale_factor=config.DOWNSCALE_FACTOR,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, 
                            num_workers=0, pin_memory=False)
    
    model = ModelA_FlexibleSR(meta_dim=14).to(device)

    # Starte mit reinem L1 Loss (alpha=0.0)
    criterion = Masked3DSSIMAndL1Loss(window_size=7, data_range=1.0, alpha=0.0).to(device)

    # Adam + Decoupled Weight Decay (schützt vor Overfitting)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4) 

    # AMP schaltet bei großen convolutions von 32-bit auf 16-bit runter
    # scaler multipliziert kleine losses mit grißem Faktor, sodass auch kleine Gradienten in 16-bit Format passen
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
    

    # 4. TRAININGSSCHLEIFE

    epoch = 0
    global_step = 0

    train_loss_history = []
    val_loss_history = []

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    CHECKPOINT_PATH = "Models/latest_checkpoint.pth"
    BEST_MODEL_PATH = "Models/model_A_best.pth"

    # Vorhandenen Checkpoint laden
    if os.path.exists(CHECKPOINT_PATH):

        print(f"\nCheckpoint gefunden: {CHECKPOINT_PATH}")
        print("Lade vorherigen Trainingszustand...")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scaler is not None and checkpoint["scaler_state_dict"] is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]

        best_val_loss = checkpoint["best_val_loss"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]

        criterion.alpha = checkpoint["criterion_alpha"]

        train_loss_history = checkpoint["train_loss_history"]
        val_loss_history = checkpoint["val_loss_history"]

        print(f"Fortsetzung ab Epoche {epoch + 1}")
        print(f"Global Step: {global_step}")
        print(f"Best Val Loss: {best_val_loss:.6f}")
        print(f"Epochen ohne Verbesserung: {epochs_without_improvement}")
        print(f"Loss alpha: {criterion.alpha}")

    else:
        print("\nKein Checkpoint vorhanden. Starte neues Training.")

    
    degradation = DegradationLayer(sigma=0.8, downscale_factor=config.DOWNSCALE_FACTOR).to(device)

    global_step = max(
        global_step,
        epoch * len(train_loader)
    )
    
    # ==========================================
    # WEIGHTS & BIASES EXPERIMENT TRACKING
    # ==========================================

    run = wandb.init(
        project="master-thesis",
        entity="william-quan18-uke",
        name="ModelA_FlexibleSR_baseline",

        config={
            # Modell
            "model": "ModelA_FlexibleSR",
            "meta_dim": 14,

            # Training
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "batch_size": config.BATCH_SIZE,
            "patch_size": config.PATCH_SIZE,

            # Daten
            "downscale_factor": config.DOWNSCALE_FACTOR,
            "max_measurements": config.MAX_MEASUREMENTS,
            "num_patches_per_epoch": config.NUM_PATCHES_PER_EPOCH,
            "b0_threshold": config.B0_THRESHOLD,
            "min_dwi_b": config.MIN_DWI_B,
            "max_dwi_b": config.MAX_DWI_B,

            # Loss
            "loss_function": "Masked3DSSIMAndL1Loss",
            "initial_alpha": 0.0,
            "alpha_after_step_500": 0.5,
            "ssim_window_size": 7,

            # Gewichtung der Loss-Komponenten
            "weight_b0": config.WEIGHT_B0,
            "weight_dwi": config.WEIGHT_DWI,
            "lambda_dc": config.LAMBDA_DC,

            # Degradation
            "degradation_sigma": 0.8,

            # Hardware
            "amp_enabled": scaler is not None,
        }
    )

    # Early Stopping
    PATIENCE = 15       # Anzahl Epochen ohne Verbesserung

    TEST_RUN = False
    TEST_EPOCHS = 50
    while True:
        epoch += 1
        model.train()
        epoch_loss = 0.0
        epoch_dc_loss = 0.0
        epoch_total_loss = 0.0
        
        for batch_idx, batch_data in traced_batches(train_loader):
            global_step += 1

            if global_step >= 500 and criterion.alpha < 0.5:
                criterion.alpha = 0.5
                print(f"\n[Update {global_step}] Loss-Funktion umgestellt auf 50% SSIM + 50% L1 (alpha=0.5)\n")

                best_val_loss = float("inf")
                epochs_without_improvement = 0

            x_b0, x_dwi_padded, meta_padded, valid_mask_dwi, valid_mask_b0, hr_target, hr_mask = batch_data
            
            x_b0 = x_b0.to(device)
            x_dwi_padded = x_dwi_padded.to(device)
            meta_padded = meta_padded.to(device)
            valid_mask_dwi = valid_mask_dwi.to(device)
            valid_mask_b0 = valid_mask_b0.to(device)
            hr_target = hr_target.to(device)
            hr_mask = hr_mask.to(device)

            if hr_mask.ndim == 4:
                hr_mask = hr_mask.unsqueeze(1)

            # GPU-Speicher vor dem Forward-Pass protokollieren
            if device.type == "cuda":
                allocated = torch.cuda.memory_allocated(device) / 1024**3
                reserved = torch.cuda.memory_reserved(device) / 1024**3
                free, total = torch.cuda.mem_get_info(device)

                print(
                    f"[GPU] Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | "
                    f"Allocated: {allocated:.2f} GiB | "
                    f"Reserved: {reserved:.2f} GiB | "
                    f"Free: {free / 1024**3:.2f} GiB | "
                    f"Total: {total / 1024**3:.2f} GiB"
                )

            print(
                f"[SHAPES] DWI={tuple(x_dwi_padded.shape)} | "
                f"b0={tuple(x_b0.shape)} | "
                f"HR={tuple(hr_target.shape)}"
            )
            optimizer.zero_grad()
            
            # --- Metadaten der INPUT-Richtungen für den DC-Term bauen ---
            # Für den DC-Term: Ziel = dem Input. 
            # Wir kopieren die Input-Metadaten (Indizes 0-6) auf die Target-Metadaten (Indizes 7-13).
            # meta_padded: Die ersten 7 Werte beschreiben die Eingaberichtung (Ist-Zustand), die letzten 7 beschreiben die unbekannte Zielrichtung (Soll-Zustand).
            # meta_input_self: Kopiert Tensor und ersetzt die Ziel-Werte durch die Eingabe-Werte.
            # Index 0 ist immer ein gültiger Input-Kanal (kein Padding)
            # Wir setzen die Input-Richtung 0 als gemeinsames Target für ALLE Kanäle:
            meta_input_self = meta_padded.clone()
            target_meta_0 = meta_padded[:, 0:1, 0:7].expand(-1, meta_padded.shape[1], -1)
            meta_input_self[:, :, 7:14] = target_meta_0

            # === Masken für b0 und DWI vor dem Loss berechnen ===
            # Target b-Wert liegt an Index 7. Wegen der Normalisierung in dataset.py 
            # müssen wir ihn für den Vergleich mit dem Threshold wieder mit 3000 multiplizieren.
            target_bvals = meta_padded[:, 0, 7] * 3000.0
            is_b0 = (target_bvals < config.B0_THRESHOLD)
            is_dwi = ~is_b0            

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    # 1. PASS: Vorhersage der withheld Targets
                    sr_out = model(x_dwi_padded, x_b0, meta_padded, valid_mask_dwi, valid_mask_b0)
                    
                    # === Separierter und skalierter SR-Loss ===
                    loss_sr = torch.tensor(0.0, device=device)
                    
                    if is_b0.any():
                        loss_b0 = criterion(sr_out[is_b0], hr_target[is_b0], hr_mask[is_b0])
                        loss_sr += config.WEIGHT_B0 * loss_b0
                    
                    if is_dwi.any():
                        loss_dwi = criterion(sr_out[is_dwi], hr_target[is_dwi], hr_mask[is_dwi])
                        loss_sr += config.WEIGHT_DWI * loss_dwi

                    # 2. PASS: Vorhersage der 0-ten Input-DWI in HR (für DC)
                    lr_to_hr = model(x_dwi_padded, x_b0, meta_input_self, valid_mask_dwi, valid_mask_b0)  # nimmt die 0-te LR-Eingaberichtung und rechnet sie auf HR hoch
                    pred_lr = degradation(lr_to_hr)
                    lr_target_0 = x_dwi_padded[:, 0]
                    
                    diff = torch.abs(pred_lr - lr_target_0)
                    mask_brain_lr = hr_mask[:, :, ::config.DOWNSCALE_FACTOR, ::config.DOWNSCALE_FACTOR, ::config.DOWNSCALE_FACTOR]
                    loss_dc = (diff * mask_brain_lr).sum() / (mask_brain_lr.sum() + 1e-8)

                    # Gesamt-Loss
                    loss = (1 - config.LAMBDA_DC) * loss_sr + config.LAMBDA_DC * loss_dc
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                peak = torch.cuda.max_memory_allocated(device) / 1024**3
                print(f"[GPU PEAK] Epoch {epoch} | Batch {batch_idx} | {peak:.2f} GiB")
            else:
                # Dasselbe nochmal ohne AMP
                sr_out = model(x_dwi_padded, x_b0, meta_padded, valid_mask_dwi, valid_mask_b0)
                
                loss_sr = torch.tensor(0.0, device=device)
                if is_b0.any():
                    loss_sr += config.WEIGHT_B0 * criterion(sr_out[is_b0], hr_target[is_b0], hr_mask[is_b0])
                if is_dwi.any():
                    loss_sr += config.WEIGHT_DWI * criterion(sr_out[is_dwi], hr_target[is_dwi], hr_mask[is_dwi])
                
                lr_to_hr = model(x_dwi_padded, x_b0, meta_input_self, valid_mask_dwi, valid_mask_b0)
                pred_lr = degradation(lr_to_hr)
                lr_target_0 = x_dwi_padded[:, 0]  # [B, 1, D_lr, H_lr, W_lr] (5D)
                
                diff = torch.abs(pred_lr - lr_target_0)
                mask_brain_lr = hr_mask[:, :, ::config.DOWNSCALE_FACTOR, ::config.DOWNSCALE_FACTOR, ::config.DOWNSCALE_FACTOR]
                loss_dc = (diff * mask_brain_lr).sum() / (mask_brain_lr.sum() + 1e-8)
                
                loss = (1 - config.LAMBDA_DC) * loss_sr + config.LAMBDA_DC * loss_dc
                
                loss.backward()
                optimizer.step()
                
            epoch_loss += loss_sr.item() # Loggt den reinen SR-Loss passend zur Validation-Kurve
            epoch_dc_loss += loss_dc.item()
            epoch_total_loss += loss.item()
            
            # === Getrennte SR-Losses für Logging berechnen ===
            with torch.no_grad():
                if is_b0.any():
                    b0_loss_val = criterion(sr_out[is_b0], hr_target[is_b0], hr_mask[is_b0]).item()
                else:
                    b0_loss_val = 0.0
                    
                if is_dwi.any():
                    dwi_loss_val = criterion(sr_out[is_dwi], hr_target[is_dwi], hr_mask[is_dwi]).item()
                else:
                    dwi_loss_val = 0.0
            
            if batch_idx % 10 == 0:
                log_cgroup_memory(
                    f"Epoch {epoch}, Batch {batch_idx}"
                )
                print(f"Epoch [{epoch}], Batch [{batch_idx}/{len(train_loader)}]")
                print(f"  Gesamt SR-Loss: {loss_sr.item():.4f}")
                
                if is_b0.any():
                    print(f"  -> b0 SR-Loss:  {b0_loss_val:.4f} (basierend auf {is_b0.sum().item()} Bildern)")
                if is_dwi.any():
                    print(f"  -> DWI SR-Loss: {dwi_loss_val:.4f} (basierend auf {is_dwi.sum().item()} Bildern)")
                    
                print(f"  -> DC-Loss:     {loss_dc.item():.4f}")
                
        avg_train_loss = epoch_loss / len(train_loader)
        avg_train_dc_loss = epoch_dc_loss / len(train_loader)
        avg_train_total_loss = epoch_total_loss / len(train_loader)
        
        # --- VALIDATION ---

        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp=(scaler is not None),
            weight_b0=config.WEIGHT_B0,
            weight_dwi=config.WEIGHT_DWI,
            b0_threshold=config.B0_THRESHOLD
        )

        # Gewichteter Gesamt-SR-Loss
        avg_val_loss = val_metrics["sr_loss"]

        # Einzelne Loss-Komponenten
        avg_val_b0_loss = val_metrics["b0_sr_loss"]
        avg_val_dwi_loss = val_metrics["dwi_sr_loss"]

        
        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        

        # Bestes Modell speichern und Early Stopping aktualisieren
        if avg_val_loss < best_val_loss:

            best_val_loss = avg_val_loss
            epochs_without_improvement = 0

            torch.save(model.state_dict(), BEST_MODEL_PATH)

            best_marker = " [* Best Val *]"

        else:

            epochs_without_improvement += 1
            best_marker = ""


        # ==========================================
        # LOGGING TO WEIGHTS & BIASES
        # ==========================================

        run.log({
            "epoch": epoch,

            "train/sr_loss": avg_train_loss,

            "val/sr_loss": avg_val_loss,
            "val/b0_sr_loss": avg_val_b0_loss,
            "val/dwi_sr_loss": avg_val_dwi_loss,

            "val/best_sr_loss": best_val_loss
        })

            
        print(
            f"==> Ende Epoch {epoch} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val SR Loss: {avg_val_loss:.4f} | "
            f"Val b0: {avg_val_b0_loss:.4f} | "
            f"Val DWI: {avg_val_dwi_loss:.4f}"
            f"{best_marker}\n"
        )

        # Vollständigen Trainingszustand sichern
        save_checkpoint(
            path=CHECKPOINT_PATH,
            epoch=epoch,
            global_step=global_step,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            train_loss_history=train_loss_history,
            val_loss_history=val_loss_history,
        )

        print(f"Checkpoint nach Epoche {epoch} gespeichert.")

        # Gemappte MRT-Dateien zur Speicherfreigabe markieren
        print(f"\n[RAM] Entlaste Memory-Mappings nach Epoche {epoch}...")

        release_subject_memmap_pages(train_cache)
        release_subject_memmap_pages(val_cache)

        if TEST_RUN and epoch >= TEST_EPOCHS:
            print(f"\nTestlauf nach {TEST_EPOCHS} Epochen beendet.")
            break

        # Early Stopping
        if criterion.alpha == 0.5 and epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly Stopping nach Epoche {epoch}: "
                f"Validation-Loss hat sich seit {PATIENCE} Epochen "
                f"nicht ausreichend verbessert."
            )
            break

    # === MODELL SPEICHERN UND PLOTTEN (mit beiden Kurven) ===
    plot_training_loss(
        train_loss_history, 
        val_loss_history=val_loss_history, 
        config=config, 
        save_path="Figures/training_loss_model_A.png"
    )

    save_path = "Models/model_A.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\nFinales Modell gespeichert unter: {save_path} (Bestes Val-Modell unter: model_A_best.pth)")

    run.finish()

if __name__ == "__main__":
    main()