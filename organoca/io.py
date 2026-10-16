"""Reading Nikon .nd2 recordings and parsing experiment info from file paths."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import nd2


@dataclass
class Recording:
    path: Path
    stack: np.ndarray  # (T, Y, X) uint16
    times: np.ndarray  # (T,) seconds from first frame
    pixel_um: float
    info: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def fps(self) -> float:
        return float(1.0 / np.median(np.diff(self.times)))


def parse_info(path: str | Path) -> dict:
    """Guess condition / day / sample from folder and file names.

    Can be overridden later with a samples.csv (see pipeline.load_sample_table).
    """
    p = str(path)
    low = p.lower()
    if re.search(r"without\s*stim|w/o|control|mock|no[_\s-]*stim", low):
        condition = "Control"
    elif re.search(r"with\s*ach|with\s*stim|\bach\b|4-?ap", low):
        condition = "ACh"
    else:
        condition = "Unknown"
    day = None
    m = re.search(r"day\s*_?(\d+)", low) or re.search(r"(?<![a-z0-9])d(\d+)(?![0-9])", low)
    if m:
        day = int(m.group(1))
    sample = None
    m = re.match(r"(\d+)", Path(p).name)  # leading number of the file name ("3_...", "4only...")
    if m:
        sample = int(m.group(1))
    else:
        m = re.search(r"sample\s*_?(\d+)", low)
        if m:
            sample = int(m.group(1))
    return {"file": Path(p).name, "condition": condition, "day": day, "sample": sample}


def _frame_times(f: nd2.ND2File, T: int) -> np.ndarray:
    try:
        ev = f.events()
        t = np.array([e["Time [s]"] for e in ev if "Time [s]" in e], float)
        if len(t) == T:
            return t - t[0]
    except Exception:
        pass
    try:
        t = np.array([f.frame_metadata(i).channels[0].time.relativeTimeMs for i in range(T)]) / 1000.0
        return t - t[0]
    except Exception:
        pass
    period_ms = 100.0
    try:
        period_ms = f.experiment[0].parameters.periodDiff.avg or f.experiment[0].parameters.periodMs or 100.0
    except Exception:
        pass
    return np.arange(T) * period_ms / 1000.0


def read_nd2(path: str | Path, channel: int = 0, progress=None) -> Recording:
    """Load the whole time series into RAM as (T, Y, X) uint16."""
    path = Path(path)
    with nd2.ND2File(path) as f:
        sizes = dict(f.sizes)
        arr = f.to_dask()
        axes = list(sizes.keys())
        # reduce to T, Y, X
        index = []
        for ax in axes:
            if ax == "C":
                index.append(channel)
            elif ax in ("Z", "P"):
                index.append(0)
            else:
                index.append(slice(None))
        arr = arr[tuple(index)]
        if "T" not in sizes:
            arr = arr[None]
        T = arr.shape[0]
        stack = np.empty(arr.shape, dtype=np.uint16)
        chunk = 50
        for s in range(0, T, chunk):
            stack[s : s + chunk] = np.asarray(arr[s : s + chunk])
            if progress:
                progress(min(s + chunk, T) / T)
        times = _frame_times(f, T)
        vs = f.voxel_size()
        pixel_um = float(vs.x) if vs and vs.x else 1.0
    info = parse_info(path)
    return Recording(path=path, stack=stack, times=times, pixel_um=pixel_um, info=info)


def acquisition_settings(path: str | Path) -> dict:
    """Imaging settings that must match for absolute intensities to be comparable."""
    out = {}
    try:
        with nd2.ND2File(path) as f:
            ti = f.text_info
            vs = f.voxel_size()
            out["pixel_um"] = round(float(vs.x), 4) if vs and vs.x else None
    except Exception:
        return out
    txt = " ".join(str(ti.get(k, "")) for k in ("description", "capturing", "optics"))
    pats = {
        "exposure_ms": r"Exposure:\s*([\d.,]+)\s*ms",
        "binning": r"Binning:\s*(\S+)",
        "gain": r"(?:Contrast\s+)?Gain:\s*([\d.,]+)",
        "zoom": r"Zoom:\s*([\d.,]+)x",
        "laser": r"ExW:\s*(\d+);\s*Power:\s*([\d.,]+)",
        "camera": r"Camera Name:\s*([^\r\n|]+?)(?:,|\r|\n|\|)",
    }
    for k, pat in pats.items():
        m = re.search(pat, txt)
        if m:
            out[k] = " / ".join(g.strip() for g in m.groups()) if k == "laser" else m.group(1).strip()
    if ti.get("optics"):
        out["objective"] = str(ti["optics"]).strip()
    return out


def find_nd2(paths) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(p.rglob("*.nd2"))
        elif p.suffix.lower() == ".nd2":
            out.append(p)
    return out
