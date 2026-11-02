# Changelog

All notable changes to OrganoCa are listed here. Versions follow
[Semantic Versioning](https://semver.org): MAJOR.MINOR.PATCH.
- MAJOR: changes that alter results or break existing workflows.
- MINOR: new features.
- PATCH: bug fixes.

## [0.4.1] - 2026-10-23

Results change slightly (a few peaks at the very end of a recording are no longer
counted); re-analyse existing results (`organoca reanalyze <results>`).

### Fixed (second review of the v0.4.0 results)
- **Axes.** Every axis now starts and ends on a labelled value and covers all data: the
  y axis no longer starts at 0 while a trace dips below it, and the time axis ends close
  to the end of the recording (e.g. 0-105 s instead of 0-120 s for a 101-s recording).
  Raster colour bars show arrows where values lie beyond the scale and start at 20 % or
  more, so the noise of a quiet recording does not look like activity.
- **Peaks cut by the end of the recording** now need a recorded fall of at least 15 %
  (and 3x the noise), as a peak cut by the start needs a recorded rise of 15 %. A ramp
  or a level that is still rising when the recording ends is no longer an event.
- **QC:** cells whose intensity falls to the background level are excluded (their
  dF/F0 would reach -100 % or below).
- Recordings without responding cells report no mean amplitude (was 0 %).
- **Group figures:** n counts only recordings with a value (brightness: recordings with
  responding cells); mean traces are drawn only where all recordings have data (no
  jumps where a recording ends); bars say mean ± SD and the lower SD bar ends at 0;
  p values are marked as uncorrected; each group keeps its colour in every comparison;
  a cut of the scale by very bright cells is stated; pooled-cell tests are marked as
  descriptive; the OrganoCa version is in comparison.xlsx.
- **Other figures:** rank numbers of the top-cell overlay no longer overlap or touch;
  no colour bar for a single cell; exact scale bar; recording name on the top-cell
  figure; an empty responder plot says so; the raster explains its dots; PDFs keep
  images at 300 dpi; readable metric names in titles.

## [0.4.0] - 2026-10-22

Results change: fewer, more reliable events and responders (see below). Re-analyse
existing results (`organoca reanalyze <results>` or *Apply criteria to all*); a full
re-run (`organoca run <data> --force`) also re-measures the background.

### Fixed (false positives reported in the review of v0.3.0 results)
- **Noise-only traces counted as responders and ranked at the top.** The noise of
  each cell is now estimated self-consistently from its quiet frames: centre = most
  frequent value, SD = spread below it, so slow and correlated fluctuations (typical
  of dim cells in low-magnification recordings) are part of the noise. It follows the
  baseline (sigma = noise in counts / F0(t)), so a dim cell whose noise grows as it
  bleaches gets a correspondingly higher threshold. An event needs an amplitude of at
  least 5x this baseline noise (SNR) and an FWHM of at least 1 s.
- **False-event estimate.** The complete analysis (baseline included) is now run on
  upside-down copies of the non-responding cells' traces, so correlated noise and
  artefacts are seen as well. The old estimate (detector on the mirrored trace only)
  could not see them.
- Cells touching the image border are excluded (QC).
- **Several peaks marked on one transient.** An event now needs a prominence of at
  least 15 % dF/F0 and 3x the noise (dips measured on a 1-s average, so one noisy
  frame cannot split a transient), the signal must fall back by at least half of
  the peak before the next event, and events must be at least 2 s apart. Shoulders,
  ripples on the crest or the decay, and baseline bumps are no longer counted.
- **Peaks on decaying starts and steps.** A trace that only decays from the start of
  the recording has no event; a peak cut off by the start or end needs a recorded rise
  (fall) of at least 15 %; after a peak the raw intensity must come back down, so steps
  (focus or ROI shifts) are not events. Events cut by the recording are flagged.
- **Steps in dF/F0 traces.** The baseline is now a smooth curve fitted through the
  quiet frames only (Whittaker smoother, coarse to fine); the previous refinement
  could jump and cut transients off. It no longer follows oscillations or long
  responses, and is not extrapolated upwards into unobserved starts or ends.
- Very short recordings (< 20 frames) no longer crash; missing background frames are
  interpolated instead of silently switching background subtraction off; with the
  baselines min / percentile / window events are measured from the noise centre.
- **Background in whole counts.** The background ROI is now the interquartile mean
  of its pixels (was the median, which moves in steps of one count, i.e. 10-25 %
  dF/F0 for dim cells), smoothed over 2 s.
- **Axes.** Every panel of every figure is labelled ("Time (s)", "dF/F0 (%)", ...),
  shows its tick values, and every axis starts and ends on a labelled value.
- A recording without responders gets a "no responding cells" figure instead of
  keeping an outdated one.

### Changed
- Savitzky-Golay smoothing (0.7 s) before baseline and event detection
  (`--smooth-method`, `--smooth-s`), instead of a 0.3 s moving average.
- Top cells are ranked by signal-to-noise (largest event / baseline noise SD) by default.
- QC: minimum baseline SNR raised from 5 to 10 (cells only a few counts above the
  background are excluded).
- Network bursts keep their own minimum spacing (1 s, `burst_min_distance_s`).
- Settings saved by older versions (`params.json` without a version) are not reused
  for the event criteria whose meaning changed; the viewer says so.
- `--all-cells`: rank all QC-passing cells, not only responders (also from the app).
- Peaks within 1 s of the start or end are ignored; a response already under way when
  the recording starts, or not yet over when it ends, is still detected.
- New options in the Recording panel and on the command line: `--k-prominence`,
  `--min-prominence`, `--min-rel-prominence`, `--min-distance-s`, `--edge-s`,
  `--bg-smooth-s`. The trace plot shows each cell's SNR threshold.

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
