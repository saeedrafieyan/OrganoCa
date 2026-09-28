# Changelog

All notable changes to OrganoCa are listed here. Versions follow
[Semantic Versioning](https://semver.org): MAJOR.MINOR.PATCH.
- MAJOR: changes that alter results or break existing workflows.
- MINOR: new features.
- PATCH: bug fixes.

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
