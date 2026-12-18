"""DAT-SPECT loading, intensity normalisation and left/right putamen segmentation."""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, label


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def image_id_from_path(path):
    name = Path(path).name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(path).stem


def list_images(input_dir, pattern="*.nii*", exclude_substring="_seg", ids=None):
    """Return sorted NIfTI paths, optionally restricted to a set of image IDs."""
    files = sorted(p for p in Path(input_dir).glob(pattern)
                   if exclude_substring not in p.name)
    if ids is not None:
        ids = {str(i) for i in ids}
        files = [p for p in files if image_id_from_path(p) in ids]
    return files


def read_id_list(path, column=None):
    """Read a one-column (or named-column) CSV of image IDs."""
    import pandas as pd
    df = pd.read_csv(path)
    col = column if column else df.columns[0]
    return df[col].astype(str).tolist()


def load_volume(path):
    img = nib.load(str(path))
    vol = np.asarray(img.get_fdata(dtype=np.float32)).squeeze()
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"expected a 3-D image, got {vol.ndim}-D")
    return vol, img


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------
def take_axial_slab(vol, center, half_width):
    """Keep slices [center - half_width, center + half_width) along axis 2."""
    start = max(0, int(center) - half_width)
    end = min(vol.shape[2], int(center) + half_width)
    if end <= start:
        raise ValueError(f"empty slab: center={center}, volume shape={vol.shape}")
    return vol[:, :, start:end], start


def normalize_intensity(vol, lower_pct=95, upper_pct=100):
    """Clip to the [lower, upper] percentile window and rescale to [0, 1]."""
    lo, hi = np.percentile(vol, [lower_pct, upper_pct])
    if hi <= lo:
        raise ValueError("flat intensity window; cannot normalise")
    return ((np.clip(vol, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def gamma_transform(vol, gamma):
    """Power-law transform: darkens background while preserving bright striatum."""
    return np.power(vol, gamma, dtype=np.float32)


def slab_affine(affine, start):
    """Affine of the cropped slab: shift the origin by `start` voxels along axis 2."""
    new = affine.copy()
    new[:3, 3] = affine[:3, :3] @ np.array([0.0, 0.0, float(start)]) + affine[:3, 3]
    return new


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def segment_putamen_lr(volume, affine, bright_percentile=98, min_size=20, margin=2):
    """Threshold the two largest bright components and split them into left/right.

    Left/right is assigned from the world (RAS+) x-coordinate of each component
    centroid, so the labels are anatomically correct for both RAS and LAS files.

    Returns
    -------
    right_mask, left_mask : bool arrays (empty array if only one ROI was found)
    threshold : float
    """
    nonzero = volume[volume > 0]
    if nonzero.size == 0:
        raise ValueError("image is empty (all zeros)")

    threshold = float(np.percentile(nonzero, bright_percentile))
    binary = binary_fill_holes(volume >= threshold)

    labeled, n = label(binary)
    if n == 0:
        raise ValueError("no ROI found; lower BRIGHT_PERCENTILE")

    sizes = np.bincount(labeled.ravel())[1:]
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_size][:2]
    if not keep:
        raise ValueError("no ROI larger than MIN_ROI_SIZE_VOXELS")

    components = []
    for comp in keep:
        mask = labeled == comp
        if margin > 0:
            mask = binary_dilation(mask, iterations=margin)
        centroid_vox = np.array(np.nonzero(mask)).mean(axis=1)
        world_x = (affine[:3, :3] @ centroid_vox + affine[:3, 3])[0]
        components.append((world_x, mask))

    empty = np.zeros_like(volume, dtype=bool)
    if len(components) == 1:
        # one blob only: label by which side of the midline it lies on
        x, mask = components[0]
        return (mask, empty, threshold) if x > 0 else (empty, mask, threshold)

    components.sort(key=lambda c: c[0])          # most negative x = left (RAS+)
    left_mask, right_mask = components[0][1], components[1][1]
    return right_mask, left_mask, threshold


def save_mask(mask, affine, header, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    seg = nib.Nifti1Image(mask.astype(np.uint8), affine, header)
    seg.set_data_dtype(np.uint8)
    nib.save(seg, str(path))


def save_qc_figure(volume, right_mask, left_mask, title, path):
    """Axial slice with both putamen contours, for visual quality control."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage import measure

    both = right_mask | left_mask
    counts = both.sum(axis=(0, 1))
    sl = int(np.argmax(counts)) if counts.max() > 0 else volume.shape[2] // 2
    vmin, vmax = np.percentile(volume[volume > 0], [2, 98]) if (volume > 0).any() else (0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax in axes:
        ax.imshow(volume[:, :, sl].T, cmap="hot", origin="lower", vmin=vmin, vmax=vmax)
        ax.axis("off")
    for mask, colour, name in [(right_mask, "cyan", "Right"), (left_mask, "lime", "Left")]:
        for c in measure.find_contours(mask[:, :, sl].T.astype(float), 0.5):
            axes[1].plot(c[:, 1], c[:, 0], color=colour, lw=1.5, label=name)
    handles, labels = axes[1].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    if uniq:
        axes[1].legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=8)
    axes[0].set_title("Normalised image")
    axes[1].set_title(f"Putamen ROIs (slice {sl})")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def preprocess_and_segment(path, cfg, gamma, margin):
    """Full per-scan routine shared by the radiomics and deep-feature scripts.

    Returns a dict with the normalised slab (``norm``), the gamma-transformed
    slab used for segmentation (``seg_input``), both masks and the slab affine.
    """
    vol, img = load_volume(path)
    slab, start = take_axial_slab(vol, cfg.SLAB_CENTER, cfg.SLAB_HALF_WIDTH)
    norm = normalize_intensity(slab, cfg.NORM_LOWER_PCT, cfg.NORM_UPPER_PCT)
    seg_input = gamma_transform(norm, gamma)
    affine = slab_affine(img.affine, start)
    right, left, thr = segment_putamen_lr(
        seg_input, affine, cfg.BRIGHT_PERCENTILE, cfg.MIN_ROI_SIZE_VOXELS, margin)
    return {"img": img, "norm": norm, "seg_input": seg_input, "affine": affine,
            "right": right, "left": left, "threshold": thr}
