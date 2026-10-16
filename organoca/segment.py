"""Cell detection (ROIs) and background ROI."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_local
from skimage.measure import regionprops
from skimage.morphology import disk, remove_small_objects
from skimage.segmentation import expand_labels, relabel_sequential, watershed
from skimage.feature import peak_local_max

_MODEL = {}


def normalize(img: np.ndarray, lo: float = 1, hi: float = 99.8) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return ((img - a) / max(b - a, 1e-9)).clip(0, 1).astype(np.float32)


def cellpose_available() -> bool:
    try:
        import cellpose  # noqa: F401
        return True
    except Exception:
        return False


def _cellpose_model(gpu: bool):
    key = gpu
    if key not in _MODEL:
        from cellpose import models, version
        major = int(str(version).split(".")[0])
        if major >= 4:
            _MODEL[key] = (models.CellposeModel(gpu=gpu), major)
        else:
            _MODEL[key] = (models.CellposeModel(gpu=gpu, model_type="cyto3"), major)
    return _MODEL[key]


def run_cellpose(img: np.ndarray, diameter_px: float | None = None, gpu: bool = True,
                 flow_threshold: float = 0.8, cellprob_threshold: float = -3.0) -> np.ndarray:
    model, major = _cellpose_model(gpu)
    x = normalize(img, 1, 99.5)
    kw = dict(diameter=diameter_px, flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
              batch_size=32 if gpu else 8)
    if major < 4:
        kw["channels"] = [0, 0]
    res = model.eval(x, **kw)
    return np.asarray(res[0]).astype(np.int32)


def classic_segment(img: np.ndarray, diameter_px: float = 40, pixel_um: float = 0.29) -> np.ndarray:
    """Fallback without deep learning: local threshold + distance-transform watershed."""
    sm = gaussian(normalize(img), diameter_px / 10)
    th = threshold_local(sm, int(diameter_px * 3) | 1, offset=-0.02)
    fg = remove_small_objects(sm > th, int(np.pi * (diameter_px / 4) ** 2))
    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=int(diameter_px / 3), labels=fg)
    markers = np.zeros_like(dist, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-dist, markers, mask=fg).astype(np.int32)


def merge_masks(primary: np.ndarray, secondary: np.ndarray, max_overlap: float = 0.2) -> np.ndarray:
    """Add cells from `secondary` that do not overlap cells already in `primary`."""
    out = primary.astype(np.int32).copy()
    nxt = int(out.max()) + 1
    for r in regionprops(secondary):
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        if (out[rr, cc] > 0).mean() <= max_overlap:
            free = out[rr, cc] == 0
            out[rr[free], cc[free]] = nxt
            nxt += 1
    return out


def filter_masks(labels: np.ndarray, pixel_um: float, min_area_um2: float = 20.0,
                 max_area_um2: float = 2000.0) -> np.ndarray:
    area = np.bincount(labels.ravel())
    px_area = pixel_um ** 2
    bad = (area * px_area < min_area_um2) | (area * px_area > max_area_um2)
    bad[0] = False
    lab = labels.copy()
    lab[bad[labels]] = 0
    return relabel_sequential(lab)[0].astype(np.int32)


def detect_cells(maps: dict, pixel_um: float, method: str = "cellpose", sources=("mean", "dff_max"),
                 diameter_um: float | None = None, gpu: bool = True, flow_threshold: float = 0.8,
                 cellprob_threshold: float = -3.0, min_area_um2: float = 20.0,
                 max_area_um2: float = 2000.0) -> np.ndarray:
    """Segment cells on one or more maps and merge.

    'mean'    finds every dye-loaded cell (needed as denominator of the
              fraction of responding cells, silent cells included);
    'dff_max' / 'pnr' / 'corr' find cells that were active during the
              recording, even when dim in the average image.
    """
    if diameter_um:
        diameter_px = diameter_um / pixel_um
    elif pixel_um > 0.45:
        # coarse images (10x, binned): cells are only ~8-25 px wide - tell Cellpose (~12 um cells),
        # which then up-scales the image; at 20x (0.29 um/px) its automatic size works best
        diameter_px = 12.0 / pixel_um
    else:
        diameter_px = None
    labels = None
    for src in sources:
        img = maps[src]
        if src in ("dff_max", "pnr"):
            img = np.sqrt(np.clip(img, 0, None))  # compress bright outliers
        if method == "cellpose" and cellpose_available():
            m = run_cellpose(img, diameter_px, gpu, flow_threshold, cellprob_threshold)
        else:
            m = classic_segment(img, diameter_px or 12 / pixel_um, pixel_um)
        m = filter_masks(m, pixel_um, min_area_um2, max_area_um2)
        labels = m if labels is None else merge_masks(labels, m)
    return filter_masks(labels, pixel_um, min_area_um2, max_area_um2)


def sample_mask(mean_img: np.ndarray, pixel_um: float, smooth_um: float = 9.0, method: str = "otsu",
                offset: float = 0.0, min_component_frac: float = 0.1, flatten_um: float = 150.0) -> np.ndarray:
    """Outline of the organoid / tissue in the field of view.

    The mean image is log-compressed, uneven illumination and glow are removed
    by subtracting a very smooth version of it (`flatten_um`), and it is blurred
    (so single cells, dust specks and noise disappear and only the tissue
    remains as a bright blob), then thresholded (Otsu by default). Holes are filled and small
    separate pieces (< `min_component_frac` of the largest piece) dropped.
    `offset` (in units of the blurred log-intensity range) makes the outline
    tighter (> 0) or looser (< 0).
    """
    from skimage.filters import threshold_li, threshold_otsu, threshold_triangle
    from skimage.measure import label

    img = np.log1p(np.clip(mean_img - np.percentile(mean_img, 0.5), 0, None))
    if flatten_um and flatten_um > 0:
        img = img - gaussian(img, flatten_um / pixel_um)
    sm = gaussian(img, smooth_um / pixel_um)
    th = {"otsu": threshold_otsu, "li": threshold_li, "triangle": threshold_triangle}[method](sm)
    th += offset * (sm.max() - sm.min())
    fg = ndi.binary_fill_holes(sm > th)
    lab = label(fg)
    area = np.bincount(lab.ravel())
    area[0] = 0
    if area.max() == 0:
        return np.ones(mean_img.shape, bool)
    return (area >= min_component_frac * area.max())[lab]


def cells_in_mask(labels: np.ndarray, mask: np.ndarray, min_inside: float = 0.5) -> np.ndarray:
    """Keep only cells with at least `min_inside` of their area inside `mask`."""
    n = int(labels.max())
    if n == 0:
        return labels
    tot = np.bincount(labels.ravel(), minlength=n + 1)
    ins = np.bincount(labels[mask].ravel(), minlength=n + 1)
    keep = ins >= min_inside * np.maximum(tot, 1)
    keep[0] = False
    out = np.where(keep[labels], labels, 0)
    return relabel_sequential(out)[0].astype(np.int32)


def background_near_sample(mean_img: np.ndarray, sample: np.ndarray, labels: np.ndarray, pixel_um: float,
                           inner_um: float = 5.0, outer_um: float = 60.0, min_px: int = 2000):
    """Background ROI = medium surrounding the sample.

    A band `inner_um`-`outer_um` outside the sample outline, minus any
    detected cells and minus bright objects (dust, debris: > median + 3 robust
    SD of the band, grown by 5 px). This measures the medium and the scattered
    / out-of-focus light next to the tissue, i.e. what really lies under the
    cells, instead of the dark, vignetted corners of the image.
    Returns None when there is not enough medium in the field.
    """
    if sample.all():
        return None
    d_out = ndi.distance_transform_edt(~sample) * pixel_um
    band = (d_out >= inner_um) & (d_out <= outer_um)
    band &= ndi.distance_transform_edt(labels == 0) > 10
    if band.sum() < min_px:
        return None
    v = mean_img[band]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    bright = ndi.binary_dilation(mean_img > med + 3 * mad, iterations=5)
    m = band & ~bright
    return m if m.sum() >= min_px else band


def background_mask(mean_img: np.ndarray, labels: np.ndarray, percentile: float = 5.0,
                    margin_px: int = 20, min_px: int = 2000) -> np.ndarray:
    """Fallback 'cell-empty area' when the sample fills the field: the darkest
    part of the field, at least `margin_px` away from any detected cell."""
    sm = gaussian(mean_img.astype(np.float32), 5, preserve_range=True)
    far = ndi.distance_transform_edt(labels == 0) > margin_px
    if far.sum() < min_px:
        far = labels == 0
    thr = np.percentile(sm[far], percentile)
    m = far & (sm <= thr)
    if m.sum() < min_px:
        order = np.argsort(sm[far])[:min_px]
        idx = np.flatnonzero(far.ravel())[order]
        m = np.zeros(mean_img.size, bool)
        m[idx] = True
        m = m.reshape(mean_img.shape)
    return m


def ring_labels(labels: np.ndarray, inner_px: int = 2, outer_px: int = 10) -> np.ndarray:
    """Local background (neuropil) annulus around each cell, excluding all cells."""
    outer = expand_labels(labels, outer_px)
    inner = expand_labels(labels, inner_px)
    ring = outer.copy()
    ring[inner > 0] = 0
    return ring
