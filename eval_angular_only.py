"""
eval_angular_only.py

Evaluiert die reine Winkel-Super-Resolution (Model_AngularOnlySR, HR -> HR ohne räumliche Skalierung):
1. Teilt die 90 HR-Richtungen deterministisch (RandomState(42)) in Eingabe- (15/30) und Zielrichtungen (75/60) auf.
2. Synthetisiert die fehlenden HR-Zielrichtungen per Sliding-Window (32^3, Stride 16, 3D-Sinus-Gewichtung).
3. Berechnet DTI-Metriken (FA, MD) und CSD-fODFs (sh_order=4, feste Response Function aus 90-Dir-HR-GT).
4. Gibt die MAE-Werte (Signal, FA Brain/WM, MD, fODF) gegen die 90-Dir-HR-GT aus und speichert NIfTIs unter Results/AngularOnly/.
"""

import os
import numpy as np
import nibabel as nib
import torch
from dipy.core.gradients import gradient_table
from dipy.reconst.csdeconv import auto_response_ssst

import config
from dataset import FlexibleDiffusionSampler, calculate_normalization_scalar
from microstructure_inference import (
    create_3d_sinusoidal_weight,
    compute_dipy_microstructure,
    compute_fodf,
    compute_masked_mae,
)
from angular_only_model import Model_AngularOnlySR

N_INPUT_DIRS = 30  # 15 oder 30
PATCH_SIZE = 32
STRIDE = 16
MODEL_PATH = "Models/model_angular_only_best.pth"

def encode_meta_7d(bval: float, bvec: np.ndarray) -> np.ndarray:
    """7D-Metadaten: [b/3000, gx^2, gy^2, gz^2, gx*gy, gx*gz, gy*gz]."""
    g = np.asarray(bvec, dtype=np.float32)
    norm = np.linalg.norm(g)
    if norm > 1e-6:
        g = g / norm
    else:
        g = np.zeros(3, dtype=np.float32)
    return np.array(
        [bval / 3000.0, g[0]**2, g[1]**2, g[2]**2, g[0]*g[1], g[0]*g[2], g[1]*g[2]],
        dtype=np.float32,
    )

@torch.no_grad()
def predict_volume_angular_only(
    model,
    hr_dwi_in,       # [X, Y, Z, N_in]
    hr_b0_in,        # [X, Y, Z, N_b0]
    in_bvals,
    in_bvecs,
    tgt_bvals,
    tgt_bvecs,
    patch_size=32,
    stride=16,
    target_batch_size=15,
    device="cuda",
):
    """Sliding-Window-Inferenz auf HR-Gitter mit 3D-Sinus-Gewichtung (50% Overlap)."""
    model.eval()
    X, Y, Z, n_in = hr_dwi_in.shape
    n_b0 = hr_b0_in.shape[-1]
    n_tgt = len(tgt_bvals)

    dwi_t = np.transpose(hr_dwi_in, (3, 0, 1, 2)).astype(np.float32)  # [N_in, X, Y, Z]
    b0_t = np.transpose(hr_b0_in, (3, 0, 1, 2)).astype(np.float32)    # [N_b0, X, Y, Z]

    in_meta7 = np.stack([encode_meta_7d(float(b), v) for b, v in zip(in_bvals, in_bvecs)], axis=0)   # [N_in, 7]
    tgt_meta7 = np.stack([encode_meta_7d(float(b), v) for b, v in zip(tgt_bvals, tgt_bvecs)], axis=0) # [N_tgt, 7]

    xs = list(range(0, max(1, X - patch_size + 1), stride))
    if (X - patch_size) not in xs and X >= patch_size:
        xs.append(X - patch_size)
    ys = list(range(0, max(1, Y - patch_size + 1), stride))
    if (Y - patch_size) not in ys and Y >= patch_size:
        ys.append(Y - patch_size)
    zs = list(range(0, max(1, Z - patch_size + 1), stride))
    if (Z - patch_size) not in zs and Z >= patch_size:
        zs.append(Z - patch_size)

    patch_weight = create_3d_sinusoidal_weight(patch_size, min_weight=1e-3)
    vol_sum = np.zeros((X, Y, Z, n_tgt), dtype=np.float32)
    vol_weight = np.zeros((X, Y, Z), dtype=np.float32)

    vm_dwi_base = torch.ones((1, n_in), dtype=torch.bool, device=device)
    vm_b0_base = torch.ones((1, n_b0), dtype=torch.bool, device=device)

    for x in xs:
        for y in ys:
            for z in zs:
                dwi_p = torch.from_numpy(dwi_t[:, x:x+patch_size, y:y+patch_size, z:z+patch_size].copy()).to(device)
                b0_p = torch.from_numpy(b0_t[:, x:x+patch_size, y:y+patch_size, z:z+patch_size].copy()).to(device)

                preds = []
                for start in range(0, n_tgt, target_batch_size):
                    end = min(start + target_batch_size, n_tgt)
                    B_t = end - start

                    x_dwi_b = dwi_p.unsqueeze(0).unsqueeze(2).expand(B_t, -1, -1, -1, -1, -1).contiguous()
                    x_b0_b = b0_p.unsqueeze(0).unsqueeze(2).expand(B_t, -1, -1, -1, -1, -1).contiguous()

                    meta_np = np.zeros((B_t, n_in, 14), dtype=np.float32)
                    meta_np[:, :, :7] = in_meta7[None, :, :]
                    meta_np[:, :, 7:] = tgt_meta7[start:end, None, :]
                    meta_b = torch.from_numpy(meta_np).to(device)

                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        out = model(
                            x_dwi_b, x_b0_b, meta_b,
                            vm_dwi_base.expand(B_t, -1),
                            vm_b0_base.expand(B_t, -1),
                        )
                    preds.append(out.squeeze(1).float().cpu().numpy())  # [B_t, P, P, P]

                pred_all = np.transpose(np.concatenate(preds, axis=0), (1, 2, 3, 0))  # [P, P, P, N_tgt]
                vol_sum[x:x+patch_size, y:y+patch_size, z:z+patch_size] += pred_all * patch_weight[..., None]
                vol_weight[x:x+patch_size, y:y+patch_size, z:z+patch_size] += patch_weight

    return vol_sum / np.maximum(vol_weight[..., None], 1e-8)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("Results/AngularOnly", exist_ok=True)
    suffix = f"_{N_INPUT_DIRS}dir"

    nifti_path = config.VAL_NIFTI_FILES[0]
    bval_path = config.VAL_BVAL_FILES[0]
    bvec_path = config.VAL_BVEC_FILES[0]
    mask_path = config.VAL_MASK_FILES[0]

    bvals = np.loadtxt(bval_path).flatten()
    bvecs = np.loadtxt(bvec_path).T
    if bvecs.shape[0] == 3 and bvecs.shape[1] != 3:
        bvecs = bvecs.T

    mask_img = nib.load(mask_path)
    brain_mask_full = np.asanyarray(mask_img.dataobj) > 0
    affine = mask_img.affine
    full_data = np.asanyarray(nib.load(nifti_path).dataobj, dtype=np.float32)

    sampler = FlexibleDiffusionSampler(
        bvals, bvecs, config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B
    )
    rng = np.random.RandomState(42)
    sample_spec = sampler.sample(
        num_targets=90 - N_INPUT_DIRS, plot=False, rng=rng, n_dwi=N_INPUT_DIRS, p_b0_target=0.0
    )

    b0_full = full_data[..., sampler.global_b0_indices]
    dwi_full = full_data[..., sampler.global_dwi_indices]
    norm_scalar = calculate_normalization_scalar(b0_full[..., 0], brain_mask_full)

    # Identischer Crop wie in eval_spatial_only.py
    max_x = (brain_mask_full.shape[0] // config.DOWNSCALE_FACTOR) * config.DOWNSCALE_FACTOR
    max_y = (brain_mask_full.shape[1] // config.DOWNSCALE_FACTOR) * config.DOWNSCALE_FACTOR
    max_z = (brain_mask_full.shape[2] // config.DOWNSCALE_FACTOR) * config.DOWNSCALE_FACTOR
    sl = (slice(0, max_x), slice(0, max_y), slice(0, max_z))

    target_dwi_indices = [idx for _, idx in sample_spec["target_vols_info"]]
    hr_mask = brain_mask_full[sl]
    hr_b0_in = (b0_full / norm_scalar)[sl + (sample_spec["b0_indices"],)]
    hr_dwi_in = (dwi_full / norm_scalar)[sl + (sample_spec["input_indices"],)]
    hr_dwi_gt_tgt = (dwi_full / norm_scalar)[sl + (target_dwi_indices,)]

    bvals_in, bvecs_in = sample_spec["input_bvals"], sample_spec["input_bvecs"]
    bvals_tgt, bvecs_tgt = sample_spec["target_bvals"], sample_spec["target_bvecs"]
    bvals_90 = np.concatenate([bvals_in, bvals_tgt])
    bvecs_90 = np.vstack([bvecs_in, bvecs_tgt])
    b0_bvals = sample_spec["b0_bvals"]
    b0_bvecs = np.zeros((len(b0_bvals), 3), dtype=np.float32)

    model = Model_AngularOnlySR(meta_dim=14).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"Modell geladen: {MODEL_PATH}")

    print(f"\nStarte Angular-Only Inferenz ({N_INPUT_DIRS} HR-In -> {90 - N_INPUT_DIRS} HR-Target)...")
    hr_dwi_ang = predict_volume_angular_only(
        model=model,
        hr_dwi_in=hr_dwi_in,
        hr_b0_in=hr_b0_in,
        in_bvals=bvals_in,
        in_bvecs=bvecs_in,
        tgt_bvals=bvals_tgt,
        tgt_bvecs=bvecs_tgt,
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        device=device,
    )

    # Denormalisieren
    hr_b0_phys = hr_b0_in * norm_scalar
    hr_dwi_in_phys = hr_dwi_in * norm_scalar
    hr_dwi_gt_tgt_phys = hr_dwi_gt_tgt * norm_scalar
    hr_dwi_gt90_phys = np.concatenate([hr_dwi_in_phys, hr_dwi_gt_tgt_phys], axis=-1)
    hr_dwi_ang_phys = hr_dwi_ang * norm_scalar

    # DTI & fODF
    dti_gt90 = compute_dipy_microstructure(hr_dwi_gt90_phys, hr_b0_phys, bvals_90, bvecs_90, b0_bvals, hr_mask)
    dti_in = compute_dipy_microstructure(hr_dwi_in_phys, hr_b0_phys, bvals_in, bvecs_in, b0_bvals, hr_mask)
    dti_ang = compute_dipy_microstructure(hr_dwi_ang_phys, hr_b0_phys, bvals_tgt, bvecs_tgt, b0_bvals, hr_mask)

    gtab_90 = gradient_table(np.concatenate([b0_bvals, bvals_90]), np.vstack([b0_bvecs, bvecs_90]))
    gtab_in = gradient_table(np.concatenate([b0_bvals, bvals_in]), np.vstack([b0_bvecs, bvecs_in]))
    gtab_tgt = gradient_table(np.concatenate([b0_bvals, bvals_tgt]), np.vstack([b0_bvecs, bvecs_tgt]))

    vol_gt90 = np.clip(np.concatenate([hr_b0_phys, hr_dwi_gt90_phys], axis=-1), 0.0, None)
    vol_in = np.clip(np.concatenate([hr_b0_phys, hr_dwi_in_phys], axis=-1), 0.0, None)
    vol_ang = np.clip(np.concatenate([hr_b0_phys, hr_dwi_ang_phys], axis=-1), 0.0, None)

    response_gt90, _ = auto_response_ssst(gtab_90, vol_gt90, roi_radii=10, fa_thr=0.7)
    fodf_gt90 = compute_fodf(vol_gt90, gtab_90, hr_mask, response_gt90, sh_order=4)
    fodf_in = compute_fodf(vol_in, gtab_in, hr_mask, response_gt90, sh_order=4)
    fodf_ang = compute_fodf(vol_ang, gtab_tgt, hr_mask, response_gt90, sh_order=4)

    wm = hr_mask & (dti_gt90["FA"] > 0.4)
    print(f"\nSignal MAE ({90 - N_INPUT_DIRS} Target-Dir, normiert): {compute_masked_mae(hr_dwi_ang, hr_dwi_gt_tgt, hr_mask):.5f}")
    print("\n================ ANGULAR-ONLY MAE vs. HR-GT (90 RICHTUNGEN) ================")
    print(f"{'Methode':<30} | {'FA (Brain)':>10} | {'FA (WM)':>10} | {'MD*1e3':>10} | {'fODF':>10}")
    print("-" * 82)
    for label, dti_res, fodf_res in [
        (f"HR-Messung ({N_INPUT_DIRS} Dir)", dti_in, fodf_in),
        (f"Angular-Only ({90 - N_INPUT_DIRS} infer. Dir)", dti_ang, fodf_ang),
    ]:
        fa_all = compute_masked_mae(dti_res["FA"], dti_gt90["FA"], hr_mask)
        fa_wm = compute_masked_mae(dti_res["FA"], dti_gt90["FA"], wm)
        md_all = compute_masked_mae(dti_res["MD"], dti_gt90["MD"], hr_mask) * 1e3
        fodf_all = compute_masked_mae(fodf_res, fodf_gt90, hr_mask)
        print(f"{label:<30} | {fa_all:10.5f} | {fa_wm:10.5f} | {md_all:10.5f} | {fodf_all:10.5f}")
    print("============================================================================")

    nib.save(nib.Nifti1Image(dti_ang["FA"].astype(np.float32), affine), f"Results/AngularOnly/FA_AngularOnly{suffix}.nii.gz")
    nib.save(nib.Nifti1Image(dti_ang["MD"].astype(np.float32), affine), f"Results/AngularOnly/MD_AngularOnly{suffix}.nii.gz")
    nib.save(nib.Nifti1Image(fodf_ang, affine), f"Results/AngularOnly/fODF_AngularOnly{suffix}.nii.gz")
    nib.save(nib.Nifti1Image(hr_dwi_ang_phys.astype(np.float32), affine), f"Results/AngularOnly/DWI_AngularOnly{suffix}.nii.gz")
    print(f"\nGespeichert unter: Results/AngularOnly/*{suffix}.nii.gz")


if __name__ == "__main__":
    main()