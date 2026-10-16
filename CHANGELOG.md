# Changelog

All notable changes to OrganoCa are listed here. Versions follow
[Semantic Versioning](https://semver.org): MAJOR.MINOR.PATCH.
- MAJOR: changes that alter results or break existing workflows.
- MINOR: new features.
- PATCH: bug fixes.

## [0.3.0] - 2026-10-16

### Added
- **One window for everything** (`OrganoCa.bat` / `python -m organoca`):
  - Project tab: data folder, groups and recordings, analysis with a progress bar, leaving recordings out.
  - Recording tab: viewer and settings.
  - Compare & plots tab, and a Plots panel for any new or saved comparison.
- **Folders are groups.** A data folder is analysed recursively, and its sub-folders (group level, automatic or chosen) are compared:
  - within each folder (e.g. WITH vs WITHOUT stimulation per day);
  - across folders for groups with the same name (e.g. WITH: d14 vs d50);
  - all groups together.
- **Group plots:** ΔF/Fmin (protocol) or ΔF/F0 traces per group with an overlay of the means, fraction of responding cells (%), relative brightness change, per-cell distributions, cumulative distributions, event rate and activity. Each comparison has an Excel workbook with summary, statistics, recordings, cells and mean traces.
- Recording-level statistics (Welch, Mann-Whitney, Hedges' g, Holm), plus pooled-cell tests as a description.
- `organoca groups` command; `run` options `--force`, `--group-level`, `--no-compare`, `--workers`.

### Changed
- **About 5-10x faster:**
  - Activity maps, cell measurement and Cellpose run on the GPU; the maps are processed in strips, so long recordings of any size fit in GPU memory.
  - Batch runs read the next file in advance and write tables and figures in background processes.
  - Already analysed recordings are skipped.
- Results mirror the sub-folders of the data folder (default `<data>/OrganoCa_results`); earlier flat results are moved automatically.
- **Organoid outline:** uneven illumination is removed before thresholding; several organoids per field are kept (pieces >= 10% of the largest).
- **Quality check:** a cell's baseline must be >= 5x its own noise. This is independent of the camera offset. The brightness-vs-background check is now optional (off).
- **Adapts to the pixel size:** map binning (~0.6 um per pixel) and a Cellpose size hint for 10x / binned recordings.
- Sample number = leading number of the file name.
- Faster Excel writing.

### Removed
- `organoca_view.bat` and `organoca_compare.bat`, replaced by `OrganoCa.bat`.

## [0.2.0] - 2026-09-28

### Added
- **Compare two recordings** (`organoca compare`, `organoca_compare.bat`, and a button in the viewer):
  - A window to pick any two processed recordings. Both are re-analysed with the same settings.
  - Counts: responding cells and fraction responding, with Fisher's exact test.
  - Brightness per cell: peak dF/F0, absolute peak increase in counts, and peak relative to background, plus seven more per-cell measures.
  - Mann-Whitney U with Holm correction, Cliff's delta and median ratio.
  - Figures: count vs intensity, cell maps on a shared colour scale, traces, distributions, cumulative distributions. Excel/CSV/JSON output.
  - Automatic check of imaging settings (exposure, gain, binning, laser power, zoom, objective), with a warning when absolute intensities are not comparable.
- New per-cell brightness columns: `baseline_counts`, `peak_counts`, `peak_increase_counts`, `peak_vs_bg`. Two new ranking options.

## [0.1.0] - 2026-09-25

First release.

- Reading of Nikon `.nd2` time series with real frame timestamps; drift correction.
- Automatic sample (organoid) outline; only cells inside it are analysed.
- Cell detection with Cellpose on the mean image and on the peak-dF/F0 map.
- Background ROI from the medium around the sample, with dust removed and a per-frame median.
- FIJI-style intensity matrix, background subtraction, and dF/F0 with a bleach-following baseline.
- Event detection (k x noise, minimum amplitude, minimum width), with a mirrored-trace false-event estimate.
- Per-cell, per-recording and group metrics; Welch, Mann-Whitney and day-adjusted OLS statistics.
- Figures (PNG and PDF), Excel/CSV export, and an interactive napari viewer with editable cells and outline.
