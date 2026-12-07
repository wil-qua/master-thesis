# finetune_cascade_angular.py
"""
Fine-Tuning der Kaskade (Spatial-Only eingefroren -> Angular-Only):
Startet ab model_angular_only_best.pth (inkl. Epoch-0-Zero-Shot-Baseline) und
trainiert nur Angular-Only mit lr=1e-5, Cosine-Decay, max. 15 Epochen und
Early Stopping (PATIENCE=5) auf Spatial-Only-Inputs gegen echte HR-Targets;
speichert eigene Checkpoints/Modelle (model_cascade_angular_ft*.pth).
"""
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb

import config
from dataset import load_multi_subjects, HCPPatchDataset, release_subject_memmap_pages
from utils import plot_training_loss
from train import DegradationLayer, Masked3DSSIMAndL1Loss, save_checkpoint, log_cgroup_memory, traced_batches
from spatial_only_model import Model_SpatialOnlySR
from angular_only_model import Model_AngularOnlySR
from eval_cascade_spatial_angular import center_crop_3d, spatial_sr_patch_hr, evaluate_zero_shot, extract_b0_5d


def main():
    os.makedirs("Figures", exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    FINETUNE_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    MAX_EPOCHS = 15
    PATIENCE = 5
    INITIAL_ALPHA = 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    patch_size_sp = config.PATCH_SIZE
    patch_size_ang = config.PATCH_SIZE // config.DOWNSCALE_FACTOR

    spatial_ckpt_path = (
        "Models/model_spatial_only_best.pth"
        if os.path.exists("Models/model_spatial_only_best.pth")
        else "Models/model_spatial_only.pth"
    )
    init_angular_ckpt_path = (
        "Models/model_angular_only_best.pth"
        if os.path.exists("Models/model_angular_only_best.pth")
        else "Models/model_angular_only.pth"
    )

    if not os.path.exists(spatial_ckpt_path):
        raise FileNotFoundError(f"Spatial-Only-Checkpoint nicht gefunden: {spatial_ckpt_path}")
    if not os.path.exists(init_angular_ckpt_path):
        raise FileNotFoundError(f"Initialer Angular-Only-Checkpoint nicht gefunden: {init_angular_ckpt_path}")

    print(f"\nNutze Gerät: {device}")
    print(f"Eingefrorenes Spatial-Only : {spatial_ckpt_path}")
    print(f"Startgewicht Angular-Only  : {init_angular_ckpt_path}")

    print("Lade Trainings-Probanden...")
    train_cache = load_multi_subjects(
        config.TRAIN_NIFTI_FILES,
        config.TRAIN_BVAL_FILES,
        config.TRAIN_BVEC_FILES,
        config.TRAIN_MASK_FILES,
        config.B0_THRESHOLD,
        config.MIN_DWI_B,
        config.MAX_DWI_B,
        patch_size=patch_size_sp,
    )

    print("\nLade Validierungs-Probanden...")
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

    train_dataset = HCPPatchDataset(
        subjects_cache=train_cache,
        num_patches_per_epoch=config.NUM_PATCHES_PER_EPOCH,
        patch_size=patch_size_sp,
        downscale_factor=1,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=False,
    )

    val_dataset = HCPPatchDataset(
        subjects_cache=val_cache,
        num_patches_per_epoch=getattr(config, "NUM_VAL_PATCHES", 100),
        patch_size=patch_size_sp,
        downscale_factor=1,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # Stufe 1: Spatial-Only fest einfrieren (2 Kanäle: LR-DWI + LR-b0)
    spatial_model = Model_SpatialOnlySR(in_channels=2).to(device)
    spatial_model.load_state_dict(torch.load(spatial_ckpt_path, map_location=device, weights_only=True))
    spatial_model.eval()
    for p in spatial_model.parameters():
        p.requires_grad_(False)

    # Stufe 2: Angular-Only von HR-Checkpoint starten und fine-tunen
    angular_model = Model_AngularOnlySR(meta_dim=14).to(device)
    degradation = DegradationLayer(sigma=0.8, downscale_factor=config.DOWNSCALE_FACTOR).to(device)
    criterion = Masked3DSSIMAndL1Loss(window_size=7, data_range=1.0, alpha=INITIAL_ALPHA).to(device)
    optimizer = optim.AdamW(angular_model.parameters(), lr=FINETUNE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=FINETUNE_LR * 0.1)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    CHECKPOINT_PATH = "Models/latest_checkpoint_cascade_angular_ft.pth"
    BEST_MODEL_PATH = "Models/model_cascade_angular_ft_best.pth"

    epoch = 0
    global_step = 0
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    if os.path.exists(CHECKPOINT_PATH):
        print(f"\nFine-Tuning-Checkpoint gefunden: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        angular_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_val_loss = ckpt["best_val_loss"]
        epochs_without_improvement = ckpt["epochs_without_improvement"]
        criterion.alpha = ckpt.get("criterion_alpha", INITIAL_ALPHA)
        train_loss_history = ckpt["train_loss_history"]
        val_loss_history = ckpt["val_loss_history"]
        print(f"Fortsetzung ab Epoche {epoch + 1} | Best Val: {best_val_loss:.6f}")
    else:
        print(f"\nLade initiales Angular-Only-Modell: {init_angular_ckpt_path}")
        angular_model.load_state_dict(torch.load(init_angular_ckpt_path, map_location=device, weights_only=True))

        zero_shot_val = evaluate_zero_shot(
            spatial_model=spatial_model,
            angular_model=angular_model,
            degradation=degradation,
            loader=val_loader,
            criterion=criterion,
            device=device,
            patch_size_ang=patch_size_ang,
            use_amp=use_amp,
        )
        best_val_loss = zero_shot_val["sr_loss"]
        torch.save(angular_model.state_dict(), BEST_MODEL_PATH)
        print(f"Zero-Shot Val SR Loss (Epoch 0): {best_val_loss:.6f}\n")

    global_step = max(global_step, epoch * len(train_loader))

    run = wandb.init(
        project="master-thesis",
        entity="william-quan18-uke",
        name="Cascade_SpatialOnly_to_AngularOnly_FT",
        config={
            "pipeline": "SpatialOnly_frozen -> AngularOnly_finetuned",
            "init_angular_checkpoint": init_angular_ckpt_path,
            "spatial_checkpoint": spatial_ckpt_path,
            "optimizer": "AdamW",
            "learning_rate": FINETUNE_LR,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": config.BATCH_SIZE,
            "patch_size_spatial": patch_size_sp,
            "patch_size_angular": patch_size_ang,
            "downscale_factor": config.DOWNSCALE_FACTOR,
            "alpha": criterion.alpha,
            "lambda_dc": config.LAMBDA_DC,
            "amp_enabled": use_amp,
        },
    )

    while epoch < MAX_EPOCHS:
        epoch += 1
        spatial_model.eval()
        angular_model.train()
        criterion.train()

        epoch_sr_loss = 0.0
        epoch_dc_loss = 0.0
        epoch_total_loss = 0.0

        for batch_idx, batch_data in traced_batches(train_loader):
            global_step += 1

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
            x_b0_5d = extract_b0_5d(x_b0, valid_mask_b0)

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

            if hr_mask.ndim == 4:
                hr_mask = hr_mask.unsqueeze(1)

            hr_target_ang = center_crop_3d(hr_target, patch_size_ang)
            hr_mask_ang = center_crop_3d(hr_mask, patch_size_ang)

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

            meta_input_self = meta_padded.clone()
            target_meta_0 = meta_padded[:, 0:1, 0:7].expand(-1, meta_padded.shape[1], -1)
            meta_input_self[:, :, 7:14] = target_meta_0

            target_bvals = meta_padded[:, 0, 7] * 3000.0
            is_b0 = target_bvals < config.B0_THRESHOLD
            is_dwi = ~is_b0

            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                sr_out = angular_model(x_dwi_sp, x_b0_sp, meta_padded, valid_mask_dwi, valid_mask_b0)

                loss_sr = torch.tensor(0.0, device=device)
                if is_b0.any():
                    loss_sr = loss_sr + config.WEIGHT_B0 * criterion(
                        sr_out[is_b0], hr_target_ang[is_b0], hr_mask_ang[is_b0]
                    )
                if is_dwi.any():
                    loss_sr = loss_sr + config.WEIGHT_DWI * criterion(
                        sr_out[is_dwi], hr_target_ang[is_dwi], hr_mask_ang[is_dwi]
                    )

                self_rec = angular_model(x_dwi_sp, x_b0_sp, meta_input_self, valid_mask_dwi, valid_mask_b0)
                ref_0 = x_dwi_sp[:, 0]
                loss_dc = (torch.abs(self_rec - ref_0) * hr_mask_ang).sum() / (hr_mask_ang.sum() + 1e-8)

                loss = (1.0 - config.LAMBDA_DC) * loss_sr + config.LAMBDA_DC * loss_dc

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_sr_loss += loss_sr.item()
            epoch_dc_loss += loss_dc.item()
            epoch_total_loss += loss.item()

            if batch_idx % 10 == 0:
                log_cgroup_memory(f"FT Epoch {epoch}, Batch {batch_idx}")
                print(
                    f"FT Epoch [{epoch}/{MAX_EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] | "
                    f"SR-Loss: {loss_sr.item():.4f} | DC-Loss: {loss_dc.item():.4f}"
                )

        scheduler.step()

        avg_train_loss = epoch_sr_loss / len(train_loader)
        avg_train_dc_loss = epoch_dc_loss / len(train_loader)

        val_metrics = evaluate_zero_shot(
            spatial_model=spatial_model,
            angular_model=angular_model,
            degradation=degradation,
            loader=val_loader,
            criterion=criterion,
            device=device,
            patch_size_ang=patch_size_ang,
            use_amp=use_amp,
        )
        avg_val_loss = val_metrics["sr_loss"]

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(angular_model.state_dict(), BEST_MODEL_PATH)
            best_marker = " [* Best Val *]"
        else:
            epochs_without_improvement += 1
            best_marker = ""

        current_lr = optimizer.param_groups[0]["lr"]
        run.log({
            "epoch": epoch,
            "lr": current_lr,
            "train/sr_loss": avg_train_loss,
            "train/dc_loss": avg_train_dc_loss,
            "val/sr_loss": avg_val_loss,
            "val/b0_sr_loss": val_metrics["b0_sr_loss"],
            "val/dwi_sr_loss": val_metrics["dwi_sr_loss"],
            "val/best_sr_loss": best_val_loss,
        })

        print(
            f"==> Ende FT Epoch {epoch}/{MAX_EPOCHS} (lr={current_lr:.2e}) | "
            f"Train SR: {avg_train_loss:.4f} | Train DC: {avg_train_dc_loss:.4f} | "
            f"Val SR: {avg_val_loss:.4f}{best_marker}\n"
        )

        save_checkpoint(
            path=CHECKPOINT_PATH,
            epoch=epoch,
            global_step=global_step,
            model=angular_model,
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            train_loss_history=train_loss_history,
            val_loss_history=val_loss_history,
        )

        release_subject_memmap_pages(train_cache)
        release_subject_memmap_pages(val_cache)

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly Stopping nach {epoch} Fine-Tuning-Epochen ({PATIENCE} Epochen ohne Verbesserung).")
            break

    plot_training_loss(
        train_loss_history,
        val_loss_history=val_loss_history,
        config=config,
        save_path="Figures/training_loss_cascade_angular_ft.png",
    )

    final_path = "Models/model_cascade_angular_ft.pth"
    torch.save(angular_model.state_dict(), final_path)
    print(f"\nFine-Tuning abgeschlossen. Bestes Modell: {BEST_MODEL_PATH} | Finales Modell: {final_path}")
    run.finish()


if __name__ == "__main__":
    main()