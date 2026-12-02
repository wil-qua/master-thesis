# train_angular_only.py
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb

import config
from dataset import load_multi_subjects, HCPPatchDataset, release_subject_memmap_pages
from utils import plot_training_loss
from train import (
    Masked3DSSIMAndL1Loss,
    validate,
    save_checkpoint,
    log_cgroup_memory,
    traced_batches,
)
from angular_only_model import Model_AngularOnlySR


def main():
    os.makedirs("Figures", exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        total_mem = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        print(f"\nNutze Gerät: {device} ({gpu_name} | {total_mem:.1f} GB VRAM)")
    else:
        print("\nNutze Gerät: CPU")

    # Angular-Only-Parameter: keine räumliche Skalierung, 32^3 HR-Patches (gleicher VRAM wie Model A)
    PATCH_SIZE_ANG = config.PATCH_SIZE // config.DOWNSCALE_FACTOR  # 64 // 2 = 32
    DOWNSCALE_ANG = 1

    print("Lade Trainings-Probanden...")
    train_cache = load_multi_subjects(
        config.TRAIN_NIFTI_FILES, config.TRAIN_BVAL_FILES,
        config.TRAIN_BVEC_FILES, config.TRAIN_MASK_FILES,
        config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B,
    )

    print("\nLade Validierungs-Probanden...")
    val_cache = load_multi_subjects(
        config.VAL_NIFTI_FILES, config.VAL_BVAL_FILES,
        config.VAL_BVEC_FILES, config.VAL_MASK_FILES,
        config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B,
    )

    train_dataset = HCPPatchDataset(
        subjects_cache=train_cache,
        num_patches_per_epoch=config.NUM_PATCHES_PER_EPOCH,
        patch_size=PATCH_SIZE_ANG,
        downscale_factor=DOWNSCALE_ANG,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=False,
    )

    val_dataset = HCPPatchDataset(
        subjects_cache=val_cache,
        num_patches_per_epoch=getattr(config, "NUM_VAL_PATCHES", 25),
        patch_size=PATCH_SIZE_ANG,
        downscale_factor=DOWNSCALE_ANG,
        max_measurements=config.MAX_MEASUREMENTS,
        is_validation=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    model = Model_AngularOnlySR(meta_dim=14).to(device)
    criterion = Masked3DSSIMAndL1Loss(window_size=7, data_range=1.0, alpha=0.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None

    epoch = 0
    global_step = 0
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    CHECKPOINT_PATH = "Models/latest_checkpoint_angular_only.pth"
    BEST_MODEL_PATH = "Models/model_angular_only_best.pth"

    if os.path.exists(CHECKPOINT_PATH):
        print(f"\nCheckpoint gefunden: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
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
        print(f"Fortsetzung ab Epoche {epoch + 1} | Global Step: {global_step} | Best Val: {best_val_loss:.6f}")
    else:
        print("\nKein Checkpoint vorhanden. Starte neues Training.")

    global_step = max(global_step, epoch * len(train_loader))

    run = wandb.init(
        project="master-thesis",
        entity="william-quan18-uke",
        name="Model_AngularOnlySR",
        config={
            "model": "Model_AngularOnlySR",
            "meta_dim": 14,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "batch_size": config.BATCH_SIZE,
            "patch_size": PATCH_SIZE_ANG,
            "downscale_factor": DOWNSCALE_ANG,
            "max_measurements": config.MAX_MEASUREMENTS,
            "num_patches_per_epoch": config.NUM_PATCHES_PER_EPOCH,
            "loss_function": "Masked3DSSIMAndL1Loss",
            "initial_alpha": 0.0,
            "alpha_after_step_500": 0.5,
            "weight_b0": config.WEIGHT_B0,
            "weight_dwi": config.WEIGHT_DWI,
            "lambda_dc": config.LAMBDA_DC,
            "amp_enabled": scaler is not None,
        },
    )

    PATIENCE = 15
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

            optimizer.zero_grad()

            # Self-Consistency-Metadaten (Input-Richtung 0 als Target)
            meta_input_self = meta_padded.clone()
            target_meta_0 = meta_padded[:, 0:1, 0:7].expand(-1, meta_padded.shape[1], -1)
            meta_input_self[:, :, 7:14] = target_meta_0

            target_bvals = meta_padded[:, 0, 7] * 3000.0
            is_b0 = target_bvals < config.B0_THRESHOLD
            is_dwi = ~is_b0

            with torch.amp.autocast(device_type=device.type, enabled=(scaler is not None)):
                # 1. PASS: Vorhersage der withheld Zielrichtung (HR -> HR)
                sr_out = model(x_dwi_padded, x_b0, meta_padded, valid_mask_dwi, valid_mask_b0)

                loss_sr = torch.tensor(0.0, device=device)
                if is_b0.any():
                    loss_sr += config.WEIGHT_B0 * criterion(sr_out[is_b0], hr_target[is_b0], hr_mask[is_b0])
                if is_dwi.any():
                    loss_sr += config.WEIGHT_DWI * criterion(sr_out[is_dwi], hr_target[is_dwi], hr_mask[is_dwi])

                # 2. PASS: Self-Consistency auf der 0-ten HR-Eingaberichtung (ohne räumliche Degradation)
                self_rec = model(x_dwi_padded, x_b0, meta_input_self, valid_mask_dwi, valid_mask_b0)
                hr_target_0 = x_dwi_padded[:, 0]  # [B, 1, D, H, W]

                diff = torch.abs(self_rec - hr_target_0)
                loss_dc = (diff * hr_mask).sum() / (hr_mask.sum() + 1e-8)

                loss = (1.0 - config.LAMBDA_DC) * loss_sr + config.LAMBDA_DC * loss_dc

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_loss += loss_sr.item()
            epoch_dc_loss += loss_dc.item()
            epoch_total_loss += loss.item()

            if batch_idx % 10 == 0:
                log_cgroup_memory(f"Epoch {epoch}, Batch {batch_idx}")
                print(
                    f"Epoch [{epoch}] Batch [{batch_idx}/{len(train_loader)}] | "
                    f"SR-Loss: {loss_sr.item():.4f} | DC-Loss: {loss_dc.item():.4f}"
                )

        avg_train_loss = epoch_loss / len(train_loader)
        avg_train_dc_loss = epoch_dc_loss / len(train_loader)

        # --- VALIDATION (exakt deine validate-Funktion aus train.py) ---
        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp=(scaler is not None),
            weight_b0=config.WEIGHT_B0,
            weight_dwi=config.WEIGHT_DWI,
            b0_threshold=config.B0_THRESHOLD,
        )
        avg_val_loss = val_metrics["sr_loss"]
        avg_val_b0_loss = val_metrics["b0_sr_loss"]
        avg_val_dwi_loss = val_metrics["dwi_sr_loss"]

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            best_marker = " [* Best Val *]"
        else:
            epochs_without_improvement += 1
            best_marker = ""

        run.log({
            "epoch": epoch,
            "train/sr_loss": avg_train_loss,
            "train/dc_loss": avg_train_dc_loss,
            "val/sr_loss": avg_val_loss,
            "val/b0_sr_loss": avg_val_b0_loss,
            "val/dwi_sr_loss": avg_val_dwi_loss,
            "val/best_sr_loss": best_val_loss,
        })

        print(
            f"==> Ende Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
            f"Train DC: {avg_train_dc_loss:.4f} | Val SR: {avg_val_loss:.4f} | "
            f"Val b0: {avg_val_b0_loss:.4f} | Val DWI: {avg_val_dwi_loss:.4f}{best_marker}\n"
        )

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

        release_subject_memmap_pages(train_cache)
        release_subject_memmap_pages(val_cache)

        if TEST_RUN and epoch >= TEST_EPOCHS:
            print(f"\nTestlauf nach {TEST_EPOCHS} Epochen beendet.")
            break

        if criterion.alpha == 0.5 and epochs_without_improvement >= PATIENCE:
            print(f"\nEarly Stopping nach Epoche {epoch} ({PATIENCE} Epochen ohne Verbesserung).")
            break

    plot_training_loss(
        train_loss_history,
        val_loss_history=val_loss_history,
        config=config,
        save_path="Figures/training_loss_angular_only.png",
    )

    save_path = "Models/model_angular_only.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\nFinales Modell gespeichert unter: {save_path} (Bestes Val-Modell unter: {BEST_MODEL_PATH})")
    run.finish()


if __name__ == "__main__":
    main()