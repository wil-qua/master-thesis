"""
plot_fodf_roi.py
================
Erzeugt einen 6-Panel-fODF-Glyphen-Vergleich im Centrum Semiovale:
  1. Übersicht (Koronaler FA-Slice mit ROI-Box)
  2. Ground Truth (GT)
  3. Model A (Spatial + Angular)
  4. Spatial-Only
  5. Angular-Only (HR-Input)
  6. SH Baseline (LR-SH + Trilinear)

Unterstützt sowohl ein 2x3-Layout (empfohlen für A4-Masterarbeit) als auch
ein 1x6-Streifenlayout (für Präsentationen).
"""

import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
from dipy.core.sphere import Sphere
from dipy.core.gradients import gradient_table
from dipy.reconst.shm import sh_to_sf
import dipy.reconst.dti as dti
from dipy.reconst.csdeconv import auto_response_ssst, ConstrainedSphericalDeconvModel

import config
from dataset import FlexibleDiffusionSampler


# =============================================================================
# 1. EINSTELLUNGEN
# =============================================================================
N_INPUT_DIRS = 30                        # 15 (empfohlen für größten fODF-Kontrast) oder 30
SUFFIX = f"_{N_INPUT_DIRS}dir"           # konsistent zu Results/fODF_GT_15dir.nii.gz etc.

SPATIAL_DIR = "Results/SpatialOnly"
SPATIAL_SUFFIX = f"_{N_INPUT_DIRS}dir"

ANGULAR_DIR = "Results/AngularOnly"
ANGULAR_SUFFIX = f"_{N_INPUT_DIRS}dir"

LAYOUT = "2x3"                           # "2x3" (A4-optimiert) oder "1x6" (Breitbild)

# Mittelpunkt im Centrum Semiovale (mm)
X_MM, Y_MM, Z_MM = 20.0, -10.0, 29.0     # Zone 2 (Centrum Semiovale)
# X_MM, Y_MM, Z_MM = 19.0, -17.25, 27.5
# X_MM, Y_MM, Z_MM = 5.0, 10.25, 10.5    # Zone 6

HALF = 6                                 # 12x12 Voxel Ausschnitt im koronalen Schnitt (X-Z)
ROI_COLOR = "#ff3b30"                    # Kräftiges Rot für ROI-Box & Rahmen


# =============================================================================
# 2. HILFSFUNKTIONEN (LADEN & OPTIONALER ROI-CSD-FALLBACK)
# =============================================================================
def find_first_existing(candidates):
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def reproduce_direction_split():
    raw_bvals = np.loadtxt(config.VAL_BVAL_FILES[0]).flatten()
    raw_bvecs = np.loadtxt(config.VAL_BVEC_FILES[0]).T
    if raw_bvecs.shape[0] == 3 and raw_bvecs.shape[1] != 3:
        raw_bvecs = raw_bvecs.T

    sampler = FlexibleDiffusionSampler(
        raw_bvals, raw_bvecs, config.B0_THRESHOLD, config.MIN_DWI_B, config.MAX_DWI_B
    )
    return sampler.sample(
        num_targets=90 - N_INPUT_DIRS,
        plot=False,
        rng=np.random.RandomState(42),
        n_dwi=N_INPUT_DIRS,
        p_b0_target=0.0,
    )


def load_bvals_bvecs(bval_path, bvec_path):
    bv = np.loadtxt(bval_path).flatten()
    bg = np.loadtxt(bvec_path).T
    if bg.shape[0] == 3 and bg.shape[1] != 3:
        bg = bg.T
    return bv, bg


def build_4d_and_gtab_for_model(model_dir, prefix, sfx, dsi_gt_path, bvals_gt, bvecs_gt, is_spatial=True):
    """Lädt ein 4D-Volumen (b0 + DWI) und baut die passende DIPY-Gradiententabelle."""
    for s in (sfx, f"_{90 - N_INPUT_DIRS}dir", ""):
        dsi_nii = f"{model_dir}/DSI_{prefix}{s}.nii.gz"
        dsi_bval = f"{model_dir}/DSI_{prefix}{s}.bval"
        dsi_bvec = f"{model_dir}/DSI_{prefix}{s}.bvec"
        if os.path.exists(dsi_nii) and os.path.exists(dsi_bval) and os.path.exists(dsi_bvec):
            vol = np.clip(np.nan_to_num(nib.load(dsi_nii).get_fdata().astype(np.float32), nan=0.0), 0.0, None)
            bv, bg = load_bvals_bvecs(dsi_bval, dsi_bvec)
            return vol, gradient_table(bvals=bv, bvecs=bg)

    dwi_path = find_first_existing([
        f"{model_dir}/DWI_{prefix}{sfx}.nii.gz",
        f"{model_dir}/DWI_{prefix}_{90 - N_INPUT_DIRS}dir.nii.gz",
        f"{model_dir}/DWI_{prefix}.nii.gz",
    ])
    if dwi_path is None:
        raise FileNotFoundError(f"Keine DWI/DSI-Datei für {prefix} in '{model_dir}' gefunden.")

    dwi = np.clip(np.nan_to_num(nib.load(dwi_path).get_fdata().astype(np.float32), nan=0.0), 0.0, None)
    n_dirs = dwi.shape[-1]

    vol_gt = np.clip(nib.load(dsi_gt_path).get_fdata().astype(np.float32), 0.0, None)
    b0_mask = bvals_gt <= config.B0_THRESHOLD
    b0_vols = vol_gt[..., b0_mask]
    b0_bvals = bvals_gt[b0_mask]
    b0_bvecs = np.zeros((len(b0_bvals), 3), dtype=np.float32)

    sample_spec = reproduce_direction_split()
    if is_spatial and n_dirs == N_INPUT_DIRS:
        dwi_bvals, dwi_bvecs = sample_spec["input_bvals"], sample_spec["input_bvecs"]
    elif (not is_spatial) and n_dirs == int(np.sum(~b0_mask)):
        dwi_bvals, dwi_bvecs = bvals_gt[~b0_mask], bvecs_gt[~b0_mask]
    elif n_dirs == len(sample_spec["target_bvals"]):
        dwi_bvals, dwi_bvecs = sample_spec["target_bvals"], sample_spec["target_bvecs"]
    elif n_dirs == 90:
        dwi_bvals = np.concatenate([sample_spec["input_bvals"], sample_spec["target_bvals"]])
        dwi_bvecs = np.vstack([sample_spec["input_bvecs"], sample_spec["target_bvecs"]])
    else:
        raise ValueError(f"Unerwartete Richtungsanzahl in {dwi_path}: {n_dirs}.")

    vol_4d = np.concatenate([b0_vols, dwi], axis=-1)
    gtab = gradient_table(
        bvals=np.concatenate([b0_bvals, dwi_bvals]),
        bvecs=np.vstack([b0_bvecs, dwi_bvecs]),
    )
    return vol_4d, gtab


def fit_csd_roi(vol_4d, gtab, response, xs, cy, zs, sh_order):
    """Fittet CSD ausschließlich in der 12x12-ROI (dauert < 1 Sekunde)."""
    roi_4d = np.clip(vol_4d[xs, cy : cy + 1, zs, :], 0.0, None)
    try:
        csd_model = ConstrainedSphericalDeconvModel(gtab, response, sh_order_max=sh_order)
    except TypeError:
        csd_model = ConstrainedSphericalDeconvModel(gtab, response, sh_order=sh_order)
    csd_fit = csd_model.fit(roi_4d)
    return np.nan_to_num(csd_fit.shm_coeff[:, 0, :, :], nan=0.0)


def fit_fa_roi(vol_4d, gtab, xs, cy, zs):
    """Fittet DTI-FA ausschließlich in der 12x12-ROI."""
    roi_4d = np.clip(vol_4d[xs, cy : cy + 1, zs, :], 0.0, None)
    tenfit = dti.TensorModel(gtab).fit(roi_4d)
    return np.clip(np.nan_to_num(tenfit.fa[:, 0, :], nan=0.0), 0.0, 1.0)


def load_or_compute_model_roi(
    label, model_dir, prefix, sfx, is_spatial,
    xs, cy, zs, dsi_gt_path, bvals_gt, bvecs_gt, response_cache, target_lmax
):
    """Lädt vorberechnete fODF-/FA-NIfTIs oder berechnet sie als Fallback direkt in der ROI."""
    fodf_path = find_first_existing([
        f"{model_dir}/fODF_{prefix}{sfx}.nii.gz",
        f"{model_dir}/FODF_{prefix}{sfx}.nii.gz",
        f"{model_dir}/fODF_{prefix}_{90 - N_INPUT_DIRS}dir.nii.gz",
        f"{model_dir}/fODF_{prefix}.nii.gz",
    ])
    fa_path = find_first_existing([
        f"{model_dir}/FA_{prefix}{sfx}.nii.gz",
        f"{model_dir}/FA_{prefix}_{90 - N_INPUT_DIRS}dir.nii.gz",
        f"{model_dir}/FA_{prefix}.nii.gz",
    ])

    vol_4d, gtab = None, None

    if fa_path is not None:
        print(f"[{label}] FA geladen:   {fa_path}")
        fa_roi = np.clip(np.nan_to_num(nib.load(fa_path).get_fdata()[xs, cy, zs], nan=0.0), 0.0, 1.0)
    else:
        print(f"[{label}] FA nicht gefunden -> berechne DTI-FA direkt in der ROI...")
        vol_4d, gtab = build_4d_and_gtab_for_model(
            model_dir, prefix, sfx, dsi_gt_path, bvals_gt, bvecs_gt, is_spatial=is_spatial
        )
        fa_roi = fit_fa_roi(vol_4d, gtab, xs, cy, zs)

    if fodf_path is not None:
        print(f"[{label}] fODF geladen: {fodf_path}")
        sh_roi = np.nan_to_num(nib.load(fodf_path).get_fdata()[xs, cy, zs, :], nan=0.0)
    else:
        print(f"[{label}] fODF nicht gefunden -> fitte CSD (lmax={target_lmax}) direkt in der ROI...")
        if vol_4d is None:
            vol_4d, gtab = build_4d_and_gtab_for_model(
                model_dir, prefix, sfx, dsi_gt_path, bvals_gt, bvecs_gt, is_spatial=is_spatial
            )
        if response_cache["response"] is None:
            print("  -> Schätze feste GT-Response-Function aus DSI_GT...")
            vol_gt = np.clip(nib.load(dsi_gt_path).get_fdata().astype(np.float32), 0.0, None)
            gtab_gt = gradient_table(bvals=bvals_gt, bvecs=bvecs_gt)
            response_cache["response"], _ = auto_response_ssst(
                gtab_gt, vol_gt, roi_radii=10, fa_thr=0.7
            )
        sh_roi = fit_csd_roi(vol_4d, gtab, response_cache["response"], xs, cy, zs, target_lmax)

    return sh_roi, fa_roi


def sh_roi_to_sf(sh_roi, sphere):
    n_c = sh_roi.shape[-1]
    lmax = int(round((-3 + np.sqrt(1 + 8 * n_c)) / 2))
    sf = sh_to_sf(sh_roi, sphere, lmax)
    return np.clip(sf, 0.0, None)


# =============================================================================
# 3. DATEN LADEN (GT, MODEL A, SPATIAL-ONLY, ANGULAR-ONLY, SH BASELINE)
# =============================================================================
FA_GT     = f"Results/FA_GT{SUFFIX}.nii.gz"
FA_UNET   = f"Results/FA_UNet{SUFFIX}.nii.gz"
FA_SH     = f"Results/FA_SH{SUFFIX}.nii.gz"
FODF_GT   = f"Results/fODF_GT{SUFFIX}.nii.gz"
FODF_UNET = f"Results/fODF_UNet{SUFFIX}.nii.gz"
FODF_SH   = f"Results/fODF_SH{SUFFIX}.nii.gz"
DSI_GT    = f"Results/DSI_GT{SUFFIX}.nii.gz"

img = nib.load(FA_GT)
CX, CY, CZ = np.round(
    nib.affines.apply_affine(np.linalg.inv(img.affine), [X_MM, Y_MM, Z_MM])
).astype(int)

VOXEL_MM = float(img.header.get_zooms()[0])
axcodes = nib.aff2axcodes(img.affine)
opp = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
right_lbl, left_lbl = axcodes[0], opp[axcodes[0]]
top_lbl, bot_lbl    = axcodes[2], opp[axcodes[2]]

xs = slice(CX - HALF, CX + HALF)
zs = slice(CZ - HALF, CZ + HALF)

fa_gt_full = np.clip(np.nan_to_num(img.get_fdata(), nan=0.0), 0.0, 1.0)
fa_slice_full = fa_gt_full[:, CY, :]

fa_gt_roi   = fa_gt_full[xs, CY, zs]
fa_unet_roi = np.clip(np.nan_to_num(nib.load(FA_UNET).get_fdata()[xs, CY, zs], nan=0.0), 0.0, 1.0)
fa_sh_roi   = np.clip(np.nan_to_num(nib.load(FA_SH).get_fdata()[xs, CY, zs], nan=0.0), 0.0, 1.0)

sh_gt_roi   = np.nan_to_num(nib.load(FODF_GT).get_fdata()[xs, CY, zs, :], nan=0.0)
sh_unet_roi = np.nan_to_num(nib.load(FODF_UNET).get_fdata()[xs, CY, zs, :], nan=0.0)
sh_sh_roi   = np.nan_to_num(nib.load(FODF_SH).get_fdata()[xs, CY, zs, :], nan=0.0)

target_lmax = int(round((-3 + np.sqrt(1 + 8 * sh_gt_roi.shape[-1])) / 2))

bvals_gt, bvecs_gt = load_bvals_bvecs(f"Results/DSI_GT{SUFFIX}.bval", f"Results/DSI_GT{SUFFIX}.bvec")
response_cache = {"response": None}

sh_sp_roi, fa_sp_roi = load_or_compute_model_roi(
    "Spatial-Only", SPATIAL_DIR, "SpatialOnly", SPATIAL_SUFFIX, True,
    xs, CY, zs, DSI_GT, bvals_gt, bvecs_gt, response_cache, target_lmax
)
sh_ang_roi, fa_ang_roi = load_or_compute_model_roi(
    "Angular-Only", ANGULAR_DIR, "AngularOnly", ANGULAR_SUFFIX, False,
    xs, CY, zs, DSI_GT, bvals_gt, bvecs_gt, response_cache, target_lmax
)

# 2D-Winkelring in der koronalen Ebene (X = L-R, Z = S-I)
angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
ring_sphere = Sphere(x=np.cos(angles), y=np.zeros_like(angles), z=np.sin(angles))

sf_gt   = sh_roi_to_sf(sh_gt_roi,   ring_sphere)
sf_unet = sh_roi_to_sf(sh_unet_roi, ring_sphere)
sf_sp   = sh_roi_to_sf(sh_sp_roi,   ring_sphere)
sf_ang  = sh_roi_to_sf(sh_ang_roi,  ring_sphere)
sf_sh   = sh_roi_to_sf(sh_sh_roi,   ring_sphere)

# Gemeinsame Amplituden-Skalierung anhand der Ground Truth
scale = np.percentile(sf_gt, 96) + 1e-8

# Richtungsabhängige Farben (Orange-Gold = L-R, Cyan = S-I)
mid_angles = angles + (angles[1] - angles[0]) / 2.0
w = np.abs(np.cos(mid_angles)) ** 2
c_horiz = np.array([1.00, 0.55, 0.05])
c_vert  = np.array([0.00, 0.88, 1.00])
seg_colors = np.outer(w, c_horiz) + np.outer(1.0 - w, c_vert)


# =============================================================================
# 4. 6-PANEL-LAYOUT ERSTELLEN (2x3 ODER 1x6 + COLORBAR)
# =============================================================================
if LAYOUT == "2x3":
    fig = plt.figure(figsize=(14.2, 9.2), dpi=300)
    gs = fig.add_gridspec(
        2, 4, width_ratios=[1.0, 1.0, 1.0, 0.048],
        wspace=0.07, hspace=0.14
    )
    ax_loc = fig.add_subplot(gs[0, 0])
    axes = [
        fig.add_subplot(gs[0, 1]),  # Ground Truth
        fig.add_subplot(gs[0, 2]),  # Model A (Spatial + Angular)
        fig.add_subplot(gs[1, 0]),  # Spatial-Only
        fig.add_subplot(gs[1, 1]),  # Angular-Only (HR-Input)
        fig.add_subplot(gs[1, 2]),  # SH Baseline
    ]
    ax_cbar = fig.add_subplot(gs[:, 3])
    suptitle_y = 0.96
    footer_y = 0.02
elif LAYOUT == "1x6":
    fig = plt.figure(figsize=(24.5, 4.7), dpi=300)
    gs = fig.add_gridspec(
        1, 7, width_ratios=[1.05, 1.0, 1.0, 1.0, 1.0, 1.0, 0.045],
        wspace=0.06
    )
    ax_loc = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[0, i]) for i in range(1, 6)]
    ax_cbar = fig.add_subplot(gs[0, 6])
    suptitle_y = 1.03
    footer_y = -0.04
else:
    raise ValueError(f"Unbekanntes LAYOUT: {LAYOUT} (erlaubt: '2x3' oder '1x6').")

fig.suptitle(
    f"fODF Comparison in Centrum Semiovale ({N_INPUT_DIRS} Input / {90 - N_INPUT_DIRS} Target Directions)",
    fontsize=14, fontweight="bold", y=suptitle_y
)

# --- Panel 0: Ganzhirn-Übersicht (Locator Slice) ---
ax_loc.imshow(fa_slice_full.T, origin="lower", cmap="gray", vmin=0.0, vmax=0.85)

nz_x, nz_z = np.where(fa_slice_full > 0.02)
pad = 6
ax_loc.set_xlim(max(0, nz_x.min() - pad), min(fa_slice_full.shape[0] - 1, nz_x.max() + pad))
ax_loc.set_ylim(max(0, nz_z.min() - pad), min(fa_slice_full.shape[1] - 1, nz_z.max() + pad))

rect = Rectangle(
    (CX - HALF - 0.5, CZ - HALF - 0.5),
    2 * HALF, 2 * HALF,
    linewidth=2.0, edgecolor=ROI_COLOR, facecolor="none"
)
ax_loc.add_patch(rect)

lbl_kw = dict(
    color="white", fontsize=10.5, fontweight="bold",
    bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.5)
)
ax_loc.text(0.03, 0.50, left_lbl,  transform=ax_loc.transAxes, va="center", ha="left",   **lbl_kw)
ax_loc.text(0.97, 0.50, right_lbl, transform=ax_loc.transAxes, va="center", ha="right",  **lbl_kw)
ax_loc.text(0.50, 0.97, top_lbl,   transform=ax_loc.transAxes, va="top",    ha="center", **lbl_kw)
ax_loc.text(0.50, 0.03, bot_lbl,   transform=ax_loc.transAxes, va="bottom", ha="center", **lbl_kw)

ax_loc.set_title(f"Coronal Slice (y = {Y_MM:.1f} mm)", fontsize=12, fontweight="bold", pad=6)
ax_loc.set_xticks([])
ax_loc.set_yticks([])

# --- Panels 1..5: Zoom-Ansichten ---
titles = [
    "Ground Truth (GT)",
    "Model A (Spatial + Angular)",
    "Spatial-Only",
    "Angular-Only (HR-In)",
    "SH Baseline (LR-SH + Trilin.)",
]
sfs = [sf_gt, sf_unet, sf_sp, sf_ang, sf_sh]
fas = [fa_gt_roi, fa_unet_roi, fa_sp_roi, fa_ang_roi, fa_sh_roi]
nx, nz = fas[0].shape

im = None
for idx, (ax, title, sf, fa_bg) in enumerate(zip(axes, titles, sfs, fas)):
    im = ax.imshow(
        fa_bg.T, origin="lower", cmap="gray", vmin=0.0, vmax=0.85,
        extent=[-0.5, nx - 0.5, -0.5, nz - 0.5]
    )

    polys = []
    colors = []
    for ix in range(nx):
        for iz in range(nz):
            r = np.minimum(sf[ix, iz] / scale, 1.2) * 0.45
            gx = ix + r * np.cos(angles)
            gz = iz + r * np.sin(angles)

            gx_next = np.roll(gx, -1)
            gz_next = np.roll(gz, -1)
            for k in range(len(angles)):
                polys.append([(ix, iz), (gx[k], gz[k]), (gx_next[k], gz_next[k])])
                colors.append(seg_colors[k])

            ax.plot(
                np.append(gx, gx[0]), np.append(gz, gz[0]),
                color="#111111", linewidth=0.4, alpha=0.85
            )

    pc = PolyCollection(polys, facecolors=colors, edgecolors="none", alpha=0.88)
    ax.add_collection(pc)

    for spine in ax.spines.values():
        spine.set_edgecolor(ROI_COLOR)
        spine.set_linewidth(2.0)

    # Maßstabsbalken (5 mm) im Ground-Truth-Panel unten links
    if idx == 0:
        bar_mm = 5.0
        bar_vox = bar_mm / VOXEL_MM
        x0, y0 = 0.25, 0.35
        ax.plot([x0, x0 + bar_vox], [y0, y0], color="white", linewidth=3.0)
        ax.text(
            x0 + bar_vox / 2, y0 + 0.35, f"{bar_mm:.0f} mm",
            color="white", fontsize=9.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.0)
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, nz - 0.5)

# --- Colorbar & Fußzeile ---
cbar = fig.colorbar(im, cax=ax_cbar)
cbar.set_label("Fractional Anisotropy (FA)", fontsize=11.5)

fig.text(
    0.5, footer_y,
    "2D-fODF-Glyphen (Koronalebene):  Orange-Gold = Links–Rechts (L–R)  |  Cyan = Oben–Unten (S–I)  |  Gemeinsame Skalierung auf GT (96. Perzentil)",
    ha="center", va="bottom", fontsize=9.5
)

out_path = f"Results/fodf_comparison_zone2_{N_INPUT_DIRS}dir_{LAYOUT}.png"
plt.savefig(out_path, bbox_inches="tight", dpi=300)
print(f"6-Panel-fODF-Plot gespeichert unter: {out_path}")