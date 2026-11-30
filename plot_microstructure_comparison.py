"""
plot_microstructure_comparison.py
=================================
Erzeugt einen einzigen 3x4-Vergleichsplot zwischen:
  Zeile 1: Ground Truth
  Zeile 2: U-Net (Spatial + Angular / Model A)
  Zeile 3: U-Net (Spatial-Only)

Spalten:
  1. Diffusionsgewichtetes Signal (DWI – gemittelt oder einzelne Richtung)
  2. Fraktionale Anisotropie (FA)
  3. Farbkodierte Fraktionale Anisotropie (Color FA / Hauptfaserrichtung)
  4. Mittlere Diffusivität (MD)

Zusätzlich wird die mittlere Winkelabweichung (Angular Error in Grad) der
Hauptfaserrichtung (erster Eigenvektor v1) in der weißen Substanz für beide
U-Net-Varianten berechnet.
"""

import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter
import dipy.reconst.dti as dti
from dipy.core.gradients import gradient_table
from scipy.ndimage import binary_erosion, zoom

import config
from dataset import FlexibleDiffusionSampler


# =============================================================================
# 1. EINSTELLUNGEN (Hier Schicht, Dateien und Ausschnitt anpassen)
# =============================================================================
N_INPUT_DIRS = 30
SUFFIX = f"_new"       # Datei-Suffix aus microstructure_inference.py ("_new" oder "")
SPATIAL_DIR = "Results/SpatialOnly"
SPATIAL_SUFFIX = f"_{N_INPUT_DIRS}dir"   # "_30" für Hauptvergleich (30 Dir) oder "_90" für 90-Dir-Referenz

VIEW = "coronal"         # Schnittebene: "coronal", "axial" oder "sagittal"
TARGET_MM = -17.25       # Position in mm (z. B. -17.25 wie im fODF-Plot) oder None für Hirnmitte
SLICE_IDX = None         # Optional: fester Voxel-Index (überschreibt TARGET_MM)

# Einstellung für die DWI-Spalte (Spalte 1):
# None       = Mittelwert über alle Richtungen (für 3-Wege-Vergleich empfohlen,
#              da Spatial-Only die 30 Input-Dir und Model A die 60 Target-Dir enthält)
# Ganzzahl   = eine einzelne Richtung (z. B. 0)
DWI_DIR_IDX = None

# Optionaler Zoom-Ausschnitt in 2D-Voxelkoordinaten: (h_min, h_max, v_min, v_max)
# None = komplettes Gehirn wird automatisch knapp zugeschnitten
ZOOM_BOX = None

# Helligkeitsfaktor für die farbkodierte FA-Karte (identisch für alle 3 Zeilen)
COLOR_FA_GAIN = 1.0


# =============================================================================
# 2. HILFSFUNKTIONEN ZUM LADEN UND BERECHNEN
# =============================================================================
def load_3d_map(path, mask, dir_idx=None):
    """
    Lädt eine 3D- oder 4D-NIfTI-Datei, bereinigt eventuelle NaN-Werte,
    setzt negative Ausreißer auf 0 und maskiert alles außerhalb des Gehirns aus.
    """
    data = np.nan_to_num(nib.load(path).get_fdata().astype(np.float32), nan=0.0)
    if data.ndim == 4:
        data = data.mean(axis=-1) if dir_idx is None else data[..., dir_idx]
    return np.clip(data, 0.0, None) * mask


def compute_color_fa_and_v1_from_vol(vol, gtab, mask):
    """
    Fittet den Diffusionstensor (DTI) mit DIPY auf einem 4D-Volumen (b0 + DWI)
    und gibt (rgb, fa, v1) zurück.
    """
    vol = np.clip(vol.astype(np.float32), 0.0, None)
    tenfit = dti.TensorModel(gtab).fit(vol, mask=mask)

    fa = np.clip(np.nan_to_num(tenfit.fa, nan=0.0), 0.0, 1.0)
    rgb = dti.color_fa(fa, tenfit.evecs)
    rgb[~mask] = 0.0
    v1 = np.nan_to_num(tenfit.evecs[..., 0], nan=0.0)
    return rgb, fa, v1


def compute_color_fa_and_v1(dsi_nii_path, gtab, mask):
    vol = nib.load(dsi_nii_path).get_fdata().astype(np.float32)
    return compute_color_fa_and_v1_from_vol(vol, gtab, mask)


def build_spatial_only_4d_and_gtab(dsi_gt_path, bvals_gt, spatial_dwi_path):
    """
    Baut für das Spatial-Only-Modell das 4D-Volumen (b0 + 30 bzw. 90 DWI-Richtungen)
    und die passende DIPY-Gradiententabelle zusammen.
    Nutzt direkt gespeicherte DSI_SpatialOnly-Dateien falls vorhanden, sonst werden
    die b0-Bilder aus DSI_GT und der exakte 30/60-Split (Seed 42) verwendet.
    """
    dsi_sp_nii  = f"{SPATIAL_DIR}/DSI_SpatialOnly{SPATIAL_SUFFIX}.nii.gz"
    dsi_sp_bval = f"{SPATIAL_DIR}/DSI_SpatialOnly{SPATIAL_SUFFIX}.bval"
    dsi_sp_bvec = f"{SPATIAL_DIR}/DSI_SpatialOnly{SPATIAL_SUFFIX}.bvec"

    if os.path.exists(dsi_sp_nii) and os.path.exists(dsi_sp_bval) and os.path.exists(dsi_sp_bvec):
        vol_sp = nib.load(dsi_sp_nii).get_fdata().astype(np.float32)
        bv_sp = np.loadtxt(dsi_sp_bval).flatten()
        bg_sp = np.loadtxt(dsi_sp_bvec).T
        return vol_sp, gradient_table(bvals=bv_sp, bvecs=bg_sp)

    # Fallback: b0-Volumina aus DSI_GT extrahieren + mit DWI_SpatialOnly verknüpfen
    vol_gt = nib.load(dsi_gt_path).get_fdata().astype(np.float32)
    b0_mask = bvals_gt <= config.B0_THRESHOLD
    b0_vols = vol_gt[..., b0_mask]
    b0_bvals = bvals_gt[b0_mask]
    b0_bvecs = np.zeros((len(b0_bvals), 3), dtype=np.float32)

    dwi_sp = nib.load(spatial_dwi_path).get_fdata().astype(np.float32)
    n_sp_dirs = dwi_sp.shape[-1]

    # Exakt denselben 30/60-Split (Seed=42) wie in eval_spatial_only.py reproduzieren
    raw_bvals = np.loadtxt(config.VAL_BVAL_FILES[0]).flatten()
    raw_bvecs = np.loadtxt(config.VAL_BVEC_FILES[0]).T
    if raw_bvecs.shape[0] == 3 and raw_bvecs.shape[1] != 3:
        raw_bvecs = raw_bvecs.T

    sampler = FlexibleDiffusionSampler(
        raw_bvals, raw_bvecs, config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B
    )
    sample_spec = sampler.sample(
        num_targets=90-N_INPUT_DIRS, plot=False, rng=np.random.RandomState(42), n_dwi=N_INPUT_DIRS, p_b0_target=0.0
    )

    if n_sp_dirs == N_INPUT_DIRS:
        dwi_bvals = sample_spec["input_bvals"]
        dwi_bvecs = sample_spec["input_bvecs"]
    elif n_sp_dirs == 90:
        dwi_bvals = np.concatenate([sample_spec["input_bvals"], sample_spec["target_bvals"]])
        dwi_bvecs = np.vstack([sample_spec["input_bvecs"], sample_spec["target_bvecs"]])
    else:
        raise ValueError(
            f"Unerwartete Richtungsanzahl in {spatial_dwi_path}: {n_sp_dirs} (erwartet 30 oder 90)."
        )

    vol_sp = np.concatenate([b0_vols, dwi_sp], axis=-1)
    gtab_sp = gradient_table(
        bvals=np.concatenate([b0_bvals, dwi_bvals]),
        bvecs=np.vstack([b0_bvecs, dwi_bvecs]),
    )
    return vol_sp, gtab_sp


def compute_angular_error_deg(v_pred, v_ref, roi_mask):
    """
    Berechnet die mittlere und mediane Winkelabweichung (Angular Error in Grad)
    zwischen vorhergesagter Hauptfaserrichtung (v_pred) und Ground Truth (v_ref).
    """
    vp = v_pred[roi_mask]
    vr = v_ref[roi_mask]

    norm_p = np.linalg.norm(vp, axis=-1)
    norm_r = np.linalg.norm(vr, axis=-1)
    valid = (norm_p > 1e-6) & (norm_r > 1e-6)

    vp = vp[valid] / norm_p[valid, None]
    vr = vr[valid] / norm_r[valid, None]

    cos_sim = np.clip(np.abs(np.sum(vp * vr, axis=-1)), 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_sim))
    return float(angles_deg.mean()), float(np.median(angles_deg))


# =============================================================================
# 3. DATEN LADEN & FARBKODIERTE FA BERECHNEN
# =============================================================================
print("Lade Gehirnmaske und vorberechnete Karten (DWI, FA, MD)...")
mask_img = nib.load("Results/nodif_brain_mask.nii.gz")
mask = mask_img.get_fdata() > 0
affine = mask_img.affine

# Ground Truth & U-Net (Spatial + Angular / Model A)
dwi_gt   = load_3d_map(f"Results/DWI_GT{SUFFIX}.nii.gz",   mask, dir_idx=DWI_DIR_IDX)
dwi_unet = load_3d_map(f"Results/DWI_UNet{SUFFIX}.nii.gz", mask, dir_idx=DWI_DIR_IDX)

fa_gt    = load_3d_map(f"Results/FA_GT{SUFFIX}.nii.gz",    mask)
fa_unet  = load_3d_map(f"Results/FA_UNet{SUFFIX}.nii.gz",  mask)

md_gt    = load_3d_map(f"Results/MD_GT{SUFFIX}.nii.gz",    mask)
md_unet  = load_3d_map(f"Results/MD_UNet{SUFFIX}.nii.gz",  mask)

# U-Net (Spatial-Only)
spatial_dwi_path = f"{SPATIAL_DIR}/DWI_SpatialOnly{SPATIAL_SUFFIX}.nii.gz"
dwi_spatial = load_3d_map(spatial_dwi_path, mask, dir_idx=DWI_DIR_IDX)
fa_spatial  = load_3d_map(f"{SPATIAL_DIR}/FA_SpatialOnly{SPATIAL_SUFFIX}.nii.gz", mask)
md_spatial  = load_3d_map(f"{SPATIAL_DIR}/MD_SpatialOnly{SPATIAL_SUFFIX}.nii.gz", mask)

# Gradienten-Tabelle für GT & Model A (60 Zielrichtungen)
bvals = np.loadtxt(f"Results/DSI_GT{SUFFIX}.bval").flatten()
bvecs = np.loadtxt(f"Results/DSI_GT{SUFFIX}.bvec").T
gtab = gradient_table(bvals=bvals, bvecs=bvecs)

print("Berechne Diffusionstensor-Eigenvektoren & farbkodierte FA-Karten (GT, Model A & Spatial-Only)...")
rgb_gt,   fa_fit_gt,   v1_gt   = compute_color_fa_and_v1(f"Results/DSI_GT{SUFFIX}.nii.gz",   gtab, mask)
rgb_unet, fa_fit_unet, v1_unet = compute_color_fa_and_v1(f"Results/DSI_UNet{SUFFIX}.nii.gz", gtab, mask)

vol_spatial, gtab_spatial = build_spatial_only_4d_and_gtab(
    f"Results/DSI_GT{SUFFIX}.nii.gz", bvals, spatial_dwi_path
)
rgb_spatial, fa_fit_spatial, v1_spatial = compute_color_fa_and_v1_from_vol(vol_spatial, gtab_spatial, mask)

# Winkelabweichung der Hauptfaserrichtung in der weißen Substanz (erodierte Maske, FA > 0.5)
inner_mask = binary_erosion(mask, iterations=3)
wm_mask = inner_mask & (fa_fit_gt > 0.5) & (fa_fit_gt < 0.99)

# LR-Trilinear exakt aus den 30 (bzw. 15) verrauschten Eingaberichtungen laden
n_sp_dirs = int(np.sum(gtab_spatial.bvals > 50))
lr_path = os.path.join(SPATIAL_DIR, f"DSI_LR_Trilinear_{n_sp_dirs}dir.nii.gz")
vol_lr = np.clip(nib.load(lr_path).get_fdata().astype(np.float32), 0.0, None)

tenfit_lr = dti.TensorModel(gtab_spatial).fit(vol_lr, mask=mask)
fa_lr  = np.clip(np.nan_to_num(tenfit_lr.fa, nan=0.0), 0.0, 1.0) * mask
md_lr  = np.clip(np.nan_to_num(tenfit_lr.md, nan=0.0), 0.0, None) * mask
rgb_lr = dti.color_fa(fa_lr, tenfit_lr.evecs)
rgb_lr[~mask] = 0.0
v1_lr  = np.nan_to_num(tenfit_lr.evecs[..., 0], nan=0.0)

dwi_lr_vols = vol_lr[..., gtab_spatial.bvals > 50]
dwi_lr = (dwi_lr_vols.mean(axis=-1) if DWI_DIR_IDX is None else dwi_lr_vols[..., DWI_DIR_IDX]) * mask

ang_err_lr_mean, ang_err_lr_median = compute_angular_error_deg(v1_lr, v1_gt, wm_mask)
print(f"WM Angular Error v1 | LR-Trilinear: Mean = {ang_err_lr_mean:.2f}° (Median = {ang_err_lr_median:.2f}°)")

ang_err_unet_mean, ang_err_unet_median = compute_angular_error_deg(v1_unet, v1_gt, wm_mask)
ang_err_sp_mean,   ang_err_sp_median   = compute_angular_error_deg(v1_spatial, v1_gt, wm_mask)

print(
    f"WM Angular Error v1 (FA > 0.5) | "
    f"U-Net (Spatial+Angular): Mean = {ang_err_unet_mean:.2f}° (Median = {ang_err_unet_median:.2f}°) | "
    f"U-Net (Spatial-Only): Mean = {ang_err_sp_mean:.2f}° (Median = {ang_err_sp_median:.2f}°)"
)


# =============================================================================
# 4. SCHICHT-INDEX & BILDAUSSCHNITT BESTIMMEN
# =============================================================================
view_axes = {"sagittal": 0, "coronal": 1, "axial": 2}
s_ax = view_axes[VIEW]

if SLICE_IDX is not None:
    idx = SLICE_IDX
elif TARGET_MM is not None:
    pt = [0.0, 0.0, 0.0]
    pt[s_ax] = TARGET_MM
    idx = int(round(nib.affines.apply_affine(np.linalg.inv(affine), pt)[s_ax]))
else:
    idx = int(np.median(np.where(mask)[s_ax]))


def extract_2d_slice(vol):
    sl = np.take(vol, idx, axis=s_ax)
    if sl.ndim == 3:
        return np.transpose(sl, (1, 0, 2))
    return sl.T


mask_sl = extract_2d_slice(mask)
if ZOOM_BOX is not None:
    xlim = (ZOOM_BOX[0], ZOOM_BOX[1])
    ylim = (ZOOM_BOX[2], ZOOM_BOX[3])
else:
    nz_v, nz_h = np.where(mask_sl)
    pad = 5
    xlim = (max(0, nz_h.min() - pad), min(mask_sl.shape[1] - 1, nz_h.max() + pad))
    ylim = (max(0, nz_v.min() - pad), min(mask_sl.shape[0] - 1, nz_v.max() + pad))


# =============================================================================
# 5. EINZIGEN 3x4-PLOT ERSTELLEN (MIT EXAKT GLEICH GROSSEN BILDERN)
# =============================================================================
dwi_vmax = float(np.percentile(dwi_gt[mask], 99))
dwi_title = "Mean DWI (a.u.)" if DWI_DIR_IDX is None else f"DWI Dir {DWI_DIR_IDX} (a.u.)"

row_labels = [
    "Ground Truth",
    "U-Net\n(Spatial + Angular)",
    "U-Net\n(Spatial-Only)",
    "LR-Trilinear\n(2× Downsampled)",
]

columns = [
    {
        "title": dwi_title,
        "vols": [dwi_gt, dwi_unet, dwi_spatial, dwi_lr],
        "is_rgb": False, "vmin": 0.0, "vmax": dwi_vmax, "fmt": "%.0f",
    },
    {
        "title": "FA",
        "vols": [fa_gt, fa_unet, fa_spatial, fa_lr],
        "is_rgb": False, "vmin": 0.0, "vmax": 0.95, "fmt": "%.1f",
    },
    {
        "title": "Color FA",
        "vols": [
            np.clip(rgb_gt * COLOR_FA_GAIN, 0.0, 1.0),
            np.clip(rgb_unet * COLOR_FA_GAIN, 0.0, 1.0),
            np.clip(rgb_spatial * COLOR_FA_GAIN, 0.0, 1.0),
            np.clip(rgb_lr * COLOR_FA_GAIN, 0.0, 1.0),
        ],
        "is_rgb": True,
        "notes": [
            None,
            f"WM Angular Error: {ang_err_unet_mean:.2f}°",
            f"WM Angular Error: {ang_err_sp_mean:.2f}°",
            f"WM Angular Error: {ang_err_lr_mean:.2f}°",
        ],
    },
    {
        "title": r"MD ($\mathrm{mm}^2/\mathrm{s}$)",
        "vols": [md_gt, md_unet, md_spatial, md_lr],
        "is_rgb": False, "vmin": 0.0, "vmax": 0.0022, "fmt": "%.4f",
    },
]

# GridSpec mit 6 Zeilen:
# - Zeilen 0..1 = Ground Truth
# - Zeilen 2..3 = U-Net (Spatial + Angular)
# - Zeilen 4..5 = U-Net (Spatial-Only)
# - Zeilen 1..5 = vertikal zentrierte Colorbar (2/3 Gesamthöhe)
fig = plt.figure(figsize=(16.5, 13.8), dpi=300)
fig.suptitle(f"Comparison with {N_INPUT_DIRS} input directions and {90-N_INPUT_DIRS} target directions", y=0.92)
gs = GridSpec(
    nrows=8, ncols=10, figure=fig,
    width_ratios=[1.0, 0.055, 0.24, 1.0, 0.055, 0.24, 1.0, 0.16, 1.0, 0.055],
    wspace=0.06, hspace=0.10,
)

grid_positions = [
    (0, 1),     # Spalte 1: DWI + Colorbar
    (3, 4),     # Spalte 2: FA + Colorbar
    (6, None),  # Spalte 3: Color FA (RGB, ohne Colorbar)
    (8, 9),     # Spalte 4: MD + Colorbar
]

for col_idx, (col_cfg, (img_col, cb_col)) in enumerate(zip(columns, grid_positions)):
    axes_col = [
        fig.add_subplot(gs[0:2, img_col]),
        fig.add_subplot(gs[2:4, img_col]),
        fig.add_subplot(gs[4:6, img_col]),
        fig.add_subplot(gs[6:8, img_col]),
    ]

    im_ref = None
    for row_idx, (ax, vol) in enumerate(zip(axes_col, col_cfg["vols"])):
        sl = extract_2d_slice(vol)

        if col_cfg["is_rgb"]:
            ax.imshow(sl, origin="lower")
            note = col_cfg["notes"][row_idx]
            if note is not None:
                ax.text(
                    0.03, 0.04, note,
                    transform=ax.transAxes,
                    color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=2.5),
                )
        else:
            im = ax.imshow(
                sl, origin="lower", cmap="gray",
                vmin=col_cfg["vmin"], vmax=col_cfg["vmax"]
            )
            if row_idx == 0:
                im_ref = im

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")

        if col_idx == 0:
            ax.set_ylabel(row_labels[row_idx], fontsize=11.5, fontweight="bold", labelpad=10)

    axes_col[0].set_title(col_cfg["title"], fontsize=12, fontweight="bold", pad=8)

    if not col_cfg["is_rgb"] and cb_col is not None:
        cax = fig.add_subplot(gs[1:5, cb_col])
        cbar = fig.colorbar(im_ref, cax=cax, format=FormatStrFormatter(col_cfg["fmt"]))
        cbar.ax.tick_params(labelsize=9)

fig.text(
    0.5, 0.015,
    "Color FA (Hauptfaserrichtung):  Rot = Links–Rechts (L–R)  |  Grün = Vorne–Hinten (A–P)  |  Blau = Oben–Unten (S–I)",
    ha="center", va="bottom", fontsize=9.5
)

out_path = f"Results/comparison_dwi_fa_colorfa_md_{VIEW}{SUFFIX}_with_spatial_only.png"
plt.savefig(out_path, bbox_inches="tight", dpi=300)
print(f"Vergleichsplot gespeichert unter: {out_path}")