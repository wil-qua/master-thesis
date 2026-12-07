# eval_cascade_spatial_angular.py
"""
Lädt das trainierte Spatial-Only-Modell und das auf HR-Daten trainierte Angular-Only-Modell jeweils im eval()-Modus (torch.no_grad()),
lässt Spatial-Only zuerst die räumliche Rekonstruktion erzeugen und speist diese Outputs direkt (ohne Nachtraining) in Angular-Only ein.
"""
import os
import torch
from torch.utils.data import DataLoader

import config
from dataset import load_multi_subjects, HCPPatchDataset, release_subject_memmap_pages
from train import DegradationLayer, Masked3DSSIMAndL1Loss, log_cgroup_memory, traced_batches
from spatial_only_model import Model_SpatialOnlySR
from angular_only_model import Model_AngularOnlySR


def center_crop_3d(vol_5d: torch.Tensor, target_size: int) -> torch.Tensor:
    """Schneidet einen zentralen [B, C, target_size, target_size, target_size]-Block aus [B, C, D, H, W]."""
    _, _, d, h, w = vol_5d.shape
    if d == target_size and h == target_size and w == target_size:
        return vol_5d
    if d < target_size or h < target_size or w < target_size:
        raise ValueError(f"Volumen ({d}, {h}, {w}) ist kleiner als target_size={target_size}.")
    sd = (d - target_size) // 2
    sh = (h - target_size) // 2
    sw = (w - target_size) // 2
    return vol_5d[:, :, sd : sd + target_size, sh : sh + target_size, sw : sw + target_size]


@torch.no_grad()
def spatial_sr_patch_hr(
    spatial_model: torch.nn.Module,
    degradation: DegradationLayer,
    hr_vol_5d: torch.Tensor,
    hr_b0_5d: torch.Tensor,
    target_size: int,
    use_amp: bool,
) -> torch.Tensor:
    """
    Nimmt ein HR-Volumen [B, 1, D_hr, H_hr, W_hr] sowie HR-b0 [B, 1, D_hr, H_hr, W_hr],
    erzeugt den 2-Kanal-LR-Input [LR-Volumen, LR-b0], führt 2x-Spatial-SR aus und gibt
    den zentralen [B, 1, target_size, target_size, target_size]-HR-Crop zurück.
    """
    with torch.amp.autocast(device_type=hr_vol_5d.device.type, enabled=use_amp):
        lr_vol = degradation(hr_vol_5d)
        lr_b0 = degradation(hr_b0_5d)
        lr_in = torch.cat([lr_vol, lr_b0], dim=1)
        sr_hr = spatial_model(lr_in)
    return center_crop_3d(sr_hr, target_size)

@torch.no_grad()
def extract_b0_5d(x_b0: torch.Tensor, valid_mask_b0: torch.Tensor | None = None) -> torch.Tensor:
    """Gibt [B, 1, D, H, W] zurück, egal ob x_b0 bereits 5D oder 6D [B, K, 1, D, H, W] ist."""
    if x_b0.ndim == 5:
        return x_b0
    if x_b0.ndim != 6:
        raise ValueError(f"Unerwartete Dimension für x_b0: {x_b0.shape}")
    if valid_mask_b0 is not None and valid_mask_b0.ndim == 2:
        # Falls Kanal 0 gültig ist, nimm Kanal 0; sonst erstes gültiges b0 pro Batch-Element
        out = x_b0[:, 0].clone()
        for b in range(x_b0.shape[0]):
            if not bool(valid_mask_b0[b, 0].item()):
                valid_idxs = torch.where(valid_mask_b0[b])[0]
                if len(valid_idxs) > 0:
                    out[b] = x_b0[b, valid_idxs[0]]
        return out
    return x_b0[:, 0]

@torch.no_grad()
def center_crop_3d(vol: torch.Tensor, target_size: int) -> torch.Tensor:
    """Schneidet einen zentralen target_size^3-Block aus [B, D, H, W] oder [B, C, D, H, W]."""
    if vol.ndim == 4:
        _, d, h, w = vol.shape
        spatial_shape = (d, h, w)
    elif vol.ndim == 5:
        _, _, d, h, w = vol.shape
        spatial_shape = (d, h, w)
    else:
        raise ValueError(f"Erwarte 4D- oder 5D-Tensor, got shape {vol.shape}.")

    if any(dim < target_size for dim in spatial_shape):
        raise ValueError(f"Volumen {spatial_shape} ist kleiner als target_size={target_size}.")

    sd = (d - target_size) // 2
    sh = (h - target_size) // 2
    sw = (w - target_size) // 2

    if vol.ndim == 4:
        return vol[:, sd : sd + target_size, sh : sh + target_size, sw : sw + target_size]
    return vol[:, :, sd : sd + target_size, sh : sh + target_size, sw : sw + target_size]

@torch.no_grad()
def evaluate_zero_shot(
    spatial_model: torch.nn.Module,
    angular_model: torch.nn.Module,
    degradation: DegradationLayer,
    loader: DataLoader,
    criterion: Masked3DSSIMAndL1Loss,
    device: torch.device,
    patch_size_ang: int,
    use_amp: bool,
):
    spatial_model.eval()
    angular_model.eval()
    criterion.eval()

    total_sr_loss = 0.0
    total_dc_loss = 0.0
    total_combined_loss = 0.0
    total_b0_loss = 0.0
    total_dwi_loss = 0.0
    n_b0_batches = 0
    n_dwi_batches = 0
    num_batches = 0

    for batch_idx, batch_data in traced_batches(loader):
        x_b0, x_dwi_padded, meta_padded, valid_mask_dwi, valid_mask_b0, hr_target, hr_mask = batch_data

        x_b0 = x_b0.to(device)
        x_dwi_padded = x_dwi_padded.to(device)
        meta_padded = meta_padded.to(device)
        valid_mask_dwi = valid_mask_dwi.to(device)
        valid_mask_b0 = valid_mask_b0.to(device)
        hr_target = hr_target.to(device)
        hr_mask = hr_mask.to(device)

        x_b0_5d = extract_b0_5d(x_b0, valid_mask_b0)
        x_b0_ang = center_crop_3d(x_b0_5d, patch_size_ang)
        hr_target_ang = center_crop_3d(hr_target, patch_size_ang)
        hr_mask_ang = center_crop_3d(hr_mask, patch_size_ang)
        if hr_mask_ang.ndim == 4:
            hr_mask_ang = hr_mask_ang.unsqueeze(1)

        # 1. Stufe: Spatial-Only auf b0 (5D) und alle gültigen HR-Eingaberichtungen anwenden
        x_b0_sp = spatial_sr_patch_hr(spatial_model, degradation, x_b0_5d, x_b0_5d, patch_size_ang, use_amp)

        _, n_meas, _, _, _, _ = x_dwi_padded.shape
        x_dwi_sp = torch.zeros(
            (x_dwi_padded.shape[0], n_meas, 1, patch_size_ang, patch_size_ang, patch_size_ang),
            device=device,
            dtype=x_dwi_padded.dtype,
        )
        for m in range(n_meas):
            if valid_mask_dwi[:, m].any():
                x_dwi_sp[:, m] = spatial_sr_patch_hr(
                    spatial_model, degradation, x_dwi_padded[:, m], x_b0_5d, patch_size_ang, use_amp
                )

        # Self-Consistency-Metadaten (Richtung 0 als Target)
        meta_input_self = meta_padded.clone()
        target_meta_0 = meta_padded[:, 0:1, 0:7].expand(-1, meta_padded.shape[1], -1)
        meta_input_self[:, :, 7:14] = target_meta_0

        target_bvals = meta_padded[:, 0, 7] * 3000.0
        is_b0 = target_bvals < config.B0_THRESHOLD
        is_dwi = ~is_b0

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            # 2. Stufe: Zero-Shot-Vorhersage der Zielrichtung aus Spatial-Only-Outputs
            pred_target = angular_model(x_dwi_sp, x_b0_sp, meta_padded, valid_mask_dwi, valid_mask_b0)

            loss_sr = torch.tensor(0.0, device=device)
            if is_b0.any():
                b0_l = criterion(pred_target[is_b0], hr_target_ang[is_b0], hr_mask_ang[is_b0])
                loss_sr = loss_sr + config.WEIGHT_B0 * b0_l
                total_b0_loss += b0_l.item()
                n_b0_batches += 1
            if is_dwi.any():
                dwi_l = criterion(pred_target[is_dwi], hr_target_ang[is_dwi], hr_mask_ang[is_dwi])
                loss_sr = loss_sr + config.WEIGHT_DWI * dwi_l
                total_dwi_loss += dwi_l.item()
                n_dwi_batches += 1

            # Self-Consistency auf Richtung 0 (gegen Spatial-Only-Output der Richtung 0)
            self_rec = angular_model(x_dwi_sp, x_b0_sp, meta_input_self, valid_mask_dwi, valid_mask_b0)
            ref_0 = x_dwi_sp[:, 0]
            loss_dc = (torch.abs(self_rec - ref_0) * hr_mask_ang).sum() / (hr_mask_ang.sum() + 1e-8)
            loss_total = (1.0 - config.LAMBDA_DC) * loss_sr + config.LAMBDA_DC * loss_dc

        total_sr_loss += loss_sr.item()
        total_dc_loss += loss_dc.item()
        total_combined_loss += loss_total.item()
        num_batches += 1

    denom = max(num_batches, 1)
    return {
        "sr_loss": total_sr_loss / denom,
        "dc_loss": total_dc_loss / denom,
        "total_loss": total_combined_loss / denom,
        "b0_sr_loss": total_b0_loss / max(n_b0_batches, 1),
        "dwi_sr_loss": total_dwi_loss / max(n_dwi_batches, 1),
    }



def main():
    os.makedirs("Results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    patch_size_sp = config.PATCH_SIZE
    patch_size_ang = config.PATCH_SIZE // config.DOWNSCALE_FACTOR

    spatial_ckpt_path = (
        "Models/model_spatial_only_best.pth"
        if os.path.exists("Models/model_spatial_only_best.pth")
        else "Models/model_spatial_only.pth"
    )
    angular_ckpt_path = (
        "Models/model_angular_only_best.pth"
        if os.path.exists("Models/model_angular_only_best.pth")
        else "Models/model_angular_only.pth"
    )

    if not os.path.exists(spatial_ckpt_path):
        raise FileNotFoundError(f"Spatial-Only-Checkpoint nicht gefunden: {spatial_ckpt_path}")
    if not os.path.exists(angular_ckpt_path):
        raise FileNotFoundError(f"Angular-Only-Checkpoint nicht gefunden: {angular_ckpt_path}")

    print(f"Nutze Gerät: {device}")
    print(f"Lade Spatial-Only : {spatial_ckpt_path}")
    print(f"Lade Angular-Only : {angular_ckpt_path}")

    val_cache = load_multi_subjects(
        config.VAL_NIFTI_FILES,
        config.VAL_BVAL_FILES,
        config.VAL_BVEC_FILES,
        config.VAL_MASK_FILES,
        config.B0_THRESHOLD,
        config.MIN_DWI_B,
        config.MAX_DWI_B,
        patch_size=patch_size_sp,
    )

    val_dataset = HCPPatchDataset(
        subjects_cache=val_cache,
        num_patches_per_epoch=getattr(config, "NUM_VAL_PATCHES", 100),
        patch_size=patch_size_sp,
        downscale_factor=1,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    spatial_model = Model_SpatialOnlySR(in_channels=2).to(device)
    spatial_model.load_state_dict(torch.load(spatial_ckpt_path, map_location=device, weights_only=True))
    spatial_model.eval()
    for p in spatial_model.parameters():
        p.requires_grad_(False)

    angular_model = Model_AngularOnlySR(meta_dim=14).to(device)
    angular_model.load_state_dict(torch.load(angular_ckpt_path, map_location=device, weights_only=True))
    angular_model.eval()

    degradation = DegradationLayer(sigma=0.8, downscale_factor=config.DOWNSCALE_FACTOR).to(device)
    criterion = Masked3DSSIMAndL1Loss(window_size=7, data_range=1.0, alpha=0.5).to(device)

    metrics = evaluate_zero_shot(
        spatial_model=spatial_model,
        angular_model=angular_model,
        degradation=degradation,
        loader=val_loader,
        criterion=criterion,
        device=device,
        patch_size_ang=patch_size_ang,
        use_amp=use_amp,
    )

    log_cgroup_memory("Zero-Shot Cascade Ende")
    release_subject_memmap_pages(val_cache)

    print("\n=== Zero-Shot Kaskade (Spatial-Only -> Angular-Only, ohne Fine-Tuning) ===")
    print(f"  Val SR Loss     : {metrics['sr_loss']:.6f}")
    print(f"  Val DC Loss     : {metrics['dc_loss']:.6f}")
    print(f"  Val Total Loss  : {metrics['total_loss']:.6f}")
    print(f"  Val b0 SR Loss  : {metrics['b0_sr_loss']:.6f}")
    print(f"  Val DWI SR Loss : {metrics['dwi_sr_loss']:.6f}")


if __name__ == "__main__":
    main()