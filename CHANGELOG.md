# Changelog

All notable changes to OrganoCa are listed here. Versions follow
[Semantic Versioning](https://semver.org): MAJOR.MINOR.PATCH.
- MAJOR: changes that alter results or break existing workflows.
- MINOR: new features.
- PATCH: bug fixes.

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
