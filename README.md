# OrganoCa

**Automated calcium-imaging analysis of organoids (Fluo-4, Nikon `.nd2`).**

![version](https://img.shields.io/badge/version-0.2.0-blue) ![license](https://img.shields.io/badge/license-Apache--2.0-green)
<!-- After the first Zenodo release, add the DOI badge Zenodo gives you here -->

> **Using OrganoCa in your research? Please cite it** (see [How to cite](#13-how-to-cite)).

OrganoCa automates the usual manual FIJI workflow, and does it for **every cell in the field** instead of a few hand-drawn ROIs:

1. Draw ROIs on cells and on a background area.
2. Run Multi-measure.
3. Subtract background.
4. Compute ΔF/F0.
5. Count the responding cells.

It also detects calcium events, computes per-cell and per-recording metrics, compares groups statistically, and draws publication-style figures. An interactive viewer lets you check and correct every step.

```
.nd2 time series
  → drift correction
  → projections and activity maps
  → sample (organoid) outline
  → cell detection (Cellpose), keeping only cells inside the sample
  → background ROI (medium around the sample)
  → intensity of every cell in every frame (FIJI Multi-measure matrix)
  → background subtraction → ΔF/F0 → event (peak) detection
  → per-cell metrics → per-recording summary → group statistics and figures
```

---

## Contents

1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [Organising your data](#3-organising-your-data)
4. [Recommended workflow](#4-recommended-workflow)
5. [The interactive viewer](#5-the-interactive-viewer)
6. [All options explained](#6-all-options-explained)
7. [Comparing two recordings](#7-comparing-two-recordings)
8. [Command-line reference](#8-command-line-reference)
9. [Output files](#9-output-files)
10. [How the numbers are computed](#10-how-the-numbers-are-computed)
11. [Tips and troubleshooting](#11-tips-and-troubleshooting)
12. [Acknowledgements](#12-acknowledgements)
13. [How to cite](#13-how-to-cite)
14. [Versions](#14-versions)
15. [License](#15-license)

---

## 1. Installation

Tested on Windows 11 with Python 3.12 and an NVIDIA RTX 50-series GPU. A GPU is optional: Cellpose also runs on the CPU, just more slowly.

**Hardware:** a recording of 1000 frames at 1920×1200 is about 4.5 GB and is loaded fully into memory. Use at least 16 GB of RAM; 32 GB or more is comfortable.

```bash
git clone https://github.com/saeedrafieyan/OrganoCa.git
```
```bash
cd OrganoCa
```

Create a Python 3.12 environment. The example uses [uv](https://docs.astral.sh/uv/); plain `python -m venv` also works.

```bash
uv venv --python 3.12 .venv
```

Install PyTorch **with CUDA** first. RTX 50-series cards need the cu128 build; older cards can use cu121 or cu124.

```bash
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
```

Then install OrganoCa and its dependencies:

```bash
uv pip install --python .venv/Scripts/python.exe -e .
```

(`requirements.txt` lists the exact versions it was developed with.)

Check that the GPU is visible:

```bash
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"
```

The first cell detection downloads the Cellpose model (about 1.2 GB) once.

---

## 2. Quick start

Put your recordings in a folder called `Images` inside the project (sub-folders are fine), then:

| What | Windows (double-click) | Command line |
|---|---|---|
| Analyse all recordings | `organoca_run_all.bat` | `.venv/Scripts/python.exe -m organoca run Images --out results` |
| Open the viewer on one recording | drag an `.nd2` onto `organoca_view.bat` (or double-click it and choose a file) | `.venv/Scripts/python.exe -m organoca view "Images/<folder>/<file>.nd2"` |
| Compare two processed recordings | `organoca_compare.bat`, or the **Compare with another recording…** button in the viewer | `.venv/Scripts/python.exe -m organoca compare` |
| Re-analyse with new criteria (seconds) | – | `.venv/Scripts/python.exe -m organoca reanalyze results --k-sigma 4 --min-amplitude 10` |
| Rebuild group figures and statistics | – | `.venv/Scripts/python.exe -m organoca summarize results` |

A first analysis takes about 2–3 minutes per recording. Most of that time is reading the file and computing the activity maps.

---

## 3. Organising your data

OrganoCa reads **condition, day and sample** from folder and file names:

| Found in the path | Interpreted as |
|---|---|
| `without stimulation`, `control`, `mock`, `no stim` | condition **Control** |
| `with ACh`, `with stimulation`, `ACh`, `4-AP` | condition **ACh** (stimulated) |
| `DAY50`, `day_50`, `d50` | day **50** |
| `sample2`, or a leading number such as `4_...` | sample **2** / **4** |

Example layout:

```
Images/
  WITH STIMULATION_DAY50/     <file>_with ACh_sample1_001.nd2 ...
  WITHOUT STIMULATION_DAY50/  <file>_without stimulation_001.nd2 ...
  WITH STIMULATION_DAY70/     ...
```

After the first run, the guesses are written to **`results/samples.csv`**. Open it in Excel, correct any wrong condition, day or sample, save it, and run `summarize`. Your corrections are kept on every later run.

---

## 4. Recommended workflow

1. **Run everything once** with the default settings: `organoca_run_all.bat`.
2. **Check two or three recordings of each condition in the viewer.**
   - Is the **green sample outline** around the organoid, with debris and dust outside it?
   - Is the **orange background band** in the medium and not on tissue?
   - Are the cells outlined sensibly?

   Fix what's needed (see [section 5](#5-the-interactive-viewer)) and press **Save**. Saved outlines and cells are re-used when you run the batch again.
3. **Choose the event criteria** (section 3 of the panel) on those recordings. Watch the *estimated false-event rate* in the summary box and keep it below about 5%.
4. **Apply the same criteria to all recordings.** This is essential for a fair comparison:
   ```bash
   .venv/Scripts/python.exe -m organoca reanalyze results --k-sigma 4 --min-amplitude 10
   ```
5. **Read the group results:** `results/group_summary.pdf` and `results/group_statistics.csv`.

> **The experimental unit is the recording (organoid), not the cell.** Group statistics use one value per recording; pooling all cells would inflate significance.

---

## 5. The interactive viewer

Open it with `organoca_view.bat`. It loads the recording and the saved results (about 10 s), or processes the file first if it hasn't been analysed yet (1–2 minutes).

### Window layout

| Area | Content |
|---|---|
| **Centre** | The image. Scroll to zoom, drag to pan, and use the **time slider** under the image to move through the movie (▶ plays it). |
| **Left: layer list** | Show or hide layers with the eye icon. |
| **Left: layer controls** | Tools for the selected layer, such as paint, erase, fill, brush size and opacity. |
| **Right: Analysis panel** | The four option sections (see [section 6](#6-all-options-explained)), a live **summary box**, and the **Save** button. |
| **Right: Top cells table** | The ranked cells. Click a row to zoom to that cell and show its trace. |
| **Bottom: Traces** | Top: the selected cell's ΔF/F0 with detected events (▼) and the amplitude threshold (dashed). Bottom: all responding cells in grey and their mean in black. The blue line marks the current movie frame. |

### Layers

| Layer | Meaning |
|---|---|
| Recording | The movie, drift-corrected. |
| Mean projection | The average image: every dye-loaded cell. |
| SD projection | Standard-deviation projection over time (FIJI "Z project → SD"). |
| Peak ΔF/F0 | The largest bleach-corrected brightness increase of each pixel. Active cells light up here. |
| Local correlation | How similarly each pixel behaves to its neighbours. High values mark active cell bodies. |
| **Sample outline** (green) | Where the organoid is. Editable. |
| **Background ROI** (orange) | The area used as background. |
| **Cells** | Cell outlines (ROIs), one colour per cell. Editable. |
| **Top cells** | Numbered boxes around the top-ranked cells, coloured by the ranking value. |

### Everyday tasks

- **Look at a cell:** click it in the image, or its row in the *Top cells* table.
- **Fix cells:**
  1. Select the **Cells** layer.
  2. To add a cell, click **new** next to *label* to get an unused number, then paint it with the brush.
  3. To remove a cell, select the eraser and paint over it. To remove it in one click, use the fill bucket with label 0.
  4. Press **Measure cells**.
- **Fix the sample outline:** either change *outline smoothing* or *tightness* and press **Auto outline**, or edit it by hand:
  1. Select the **Sample outline** layer.
  2. Paint with label 1 to add area, or erase to remove area.
  3. Press **Apply outline / background**.
- **Change the event criteria or ranking:** just change the value. Results update immediately.
- **Save:** **Save results, tables and figures** writes the same files as a batch run, for this recording.
- **Compare:** **Compare with another recording…** opens the comparison window (section 7) with this recording as A.

Useful napari shortcuts:
- `1` eraser, `2` paint, `4` fill, `5` pick a label, `6` pan/zoom (when a labels layer is selected)
- `[` / `]` smaller / larger brush
- `Ctrl+Z` undo

---

## 6. All options explained

Sections 1 and 2 decide **which pixels are measured**, so changing them re-measures the recording (a few seconds to a minute). Sections 3 and 4 only re-analyse the saved measurements, so they update **instantly**. The command-line flag for each option is given in brackets.

### 6.1 Cell detection (Cellpose)

Finds the cell outlines. [Cellpose](https://github.com/MouseLand/cellpose) is a deep-learning cell-outlining tool.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| **Flow threshold** (`--flow-threshold`) | 0.8 | How strictly Cellpose checks that a detected shape is cell-like. Higher accepts more irregular shapes, giving more cells. Lower is stricter. | Raise it (1.0–1.5) if elongated or irregular neurons are missed. Lower it (0.4) if patches of background are detected as cells. |
| **Cell prob. threshold** (`--cellprob-threshold`) | −3 | How confident Cellpose must be that a pixel belongs to a cell. Lower counts more pixels as cell, giving more and larger cells, including dim ones. | Lower it (−4 to −6) if dim cells are missed. Raise it (−1 to 0) if outlines are too large or bleed into the background. |
| **Cell diameter** (`--diameter-um`) | 0 = automatic | Expected cell size in µm. Usually not needed. | Set it if cells are consistently split in two (value too small) or merged (value too large). |
| **Mean image** (`--sources mean`) | on | Detects cells on the average image, which finds **every** dye-loaded cell, including silent ones. | Keep it on. Silent cells are needed to calculate the *fraction responding* correctly. |
| **Peak ΔF/F0 map** (`--sources dff_max`) | on | Also detects cells on the activity map, which catches cells that were active but look dim on average. They are added only if they don't overlap a cell already found (≤ 20% overlap). | Turn it off if it adds noisy fragments. |

Buttons:
- **Detect cells:** runs Cellpose again. This replaces the current cells, so manual edits are lost.
- **Measure cells:** use this after editing cells by hand.

Also available on the command line:
- `--method classic`: a non-deep-learning fallback (threshold + watershed).
- `--cpu`: run Cellpose without a GPU.
- `--redetect`: ignore saved cells and outlines.

Size limits of 20–2000 µm² are applied to all detections.

### 6.2 Sample outline and background

Decides where the organoid is and what counts as background.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| **Only cells inside the sample** (`--whole-field` turns it off) | on | Keeps only cells with at least half their area inside the green outline, which ignores dust, debris and floating cells. | Untick it to analyse the whole field. The excluded cells come back. |
| **Outline smoothing** (`--sample-smooth-um`) | 9 µm | How strongly the average image is blurred before the organoid is found. Larger gives a smoother outline that ignores small gaps and protrusions. Smaller follows the edge closely but may pull in clusters of debris. | Larger if the outline is ragged or includes debris. Smaller if it cuts off real edges of the tissue. |
| **Outline tightness** (`--sample-offset`) | 0.00 | Shifts the brightness cut-off. Above 0 makes the outline tighter, below 0 looser. | Use small steps (±0.02–0.1), then press **Auto outline**. |
| **Background ROI** (`--bg-mode`) | medium around the sample | *Medium around the sample* (`near_sample`): a band of medium next to the organoid, with cells and bright specks removed. *Darkest cell-free area* (`darkest`): the darkest 5% of the field away from cells. | Use *darkest* only if the organoid fills the whole field. It is also used automatically when there is too little medium in view. |
| **Band from sample edge / to** (`--bg-inner-um`, `--bg-outer-um`) | 5 – 60 µm | Where the background band sits. The 5 µm gap avoids the glowing edge of the tissue. The 60 µm limit keeps it close to the organoid and away from the darker, vignetted image corners. | Widen it if the band is very thin or mostly dust. Move it outward if it still touches tissue. |

Buttons:
- **Auto outline:** re-detects the outline with the settings above, then re-measures.
- **Apply outline / background:** uses the outline as you edited it by hand, then re-measures.

### 6.3 Signal and event criteria

Defines how intensity becomes ΔF/F0 and what counts as a real calcium event.

| Option | Default | What it does |
|---|---|---|
| **Background** (`--background`) | global | *global*: subtracts the orange background ROI, frame by frame (FIJI protocol step 17). *local*: subtracts 0.7 × a small ring (2–10 px) around each cell instead; useful in dense tissue where glow from neighbouring cells adds to each cell. *none*: no subtraction. |
| **Baseline F0** (`--baseline`) | rolling | *rolling*: a baseline that follows photobleaching and slow decay (recommended). *min*: the cell's lowest value (FIJI protocol step 18, F<sub>min</sub>); sensitive to noise. *percentile*: one low value for the whole recording; doesn't follow bleaching. *window*: the mean over a chosen time period; for recordings with a baseline period before stimulation. |
| **Rolling window** (`--baseline-window-s`) | 30 s | How much time the rolling baseline looks at. It must be longer than your longest events. Shorter follows fast drift but can absorb long events; longer is more stable. |
| **Percentile** (`--baseline-percentile`) | 10 % | Used by *rolling* and *percentile*: how low in the cell's intensity distribution the baseline sits. |
| **Window from / to** (`--baseline-t0`, `--baseline-t1`) | 0 – 10 s | Only for *window*: the time period whose mean is used as F0. |
| **Event threshold, k × noise** (`--k-sigma`) | 4 SD | How far above its own baseline noise a peak must rise. This makes the rule statistical: noisy cells need bigger peaks. Higher is stricter. |
| **Min. event amplitude** (`--min-amplitude`) | 10 % | The minimum peak height in ΔF/F0, whatever the noise. It stops tiny but clean wiggles from counting. |
| **Min. event width, FWHM** (`--min-width-s`) | 0.5 s | The minimum duration at half height. It rejects single-frame spikes and camera noise; Fluo-4 transients last seconds. |
| **Responder: min. events** (`--min-events`) | 1 | Events a cell needs to count as *responding*. Use 2 or more for a stricter definition. |
| **QC: min. brightness vs bg** (`--min-contrast`) | 10 % | Excludes cells whose background-subtracted signal is less than 10% of the background. For such dim cells, ΔF/F0 is mostly noise. |

**How to judge these settings:** the summary box shows the **estimated false-event rate**. The same detector is run on the upside-down trace. Calcium signals only go up, so anything it finds there is noise. Keep that rate below about 5%.

Use **the same settings for every recording you compare.**

### 6.4 Top cells (boxes)

Only controls which cells are boxed and listed (and `top_cells.csv`). It does **not** change any statistics.

| Option | What it does |
|---|---|
| **Rank by** (`--rank-by`) | How cells are ordered: <br>• *Highest peak amplitude* (`max_amplitude_pct`): the biggest single event. <br>• *Most peaks* (`n_events`): number of events. <br>• *Highest event rate* (`event_rate_per_min`): events per minute. <br>• *Largest total activity* (`auc_pct_s_per_min`): area under the events, combining size, duration and number. <br>• *Highest signal-to-noise* (`max_snr`): the most clear-cut responses. <br>• *Highest mean amplitude* (`mean_amplitude_pct`): the average event size. <br>• *Highest max ΔF/F0* (`max_dff_pct`): the brightest moment. <br>• *Brightest* (`mean_F`): raw intensity. <br>• *Largest absolute brightness increase* (`peak_increase_counts`): biggest rise in camera counts. <br>• *Brightest peak relative to background* (`peak_vs_bg`): (F − F<sub>bg</sub>)/F<sub>bg</sub> at the peak. <br>• *Largest baseline decline* (`baseline_decline_pct`): the strongest slow decrease, i.e. a tonic response. |
| **Only cells with value ≥** (`--min-value`) | A threshold in the unit of the chosen metric. For example, rank by peak amplitude with 50 shows only cells with a peak of at least 50% ΔF/F0. |
| **Show top N** (`--top-n`) | How many boxes to show; 0 means all cells that pass. |
| **Responders only** | Rank only responding cells. Untick it to include silent cells, for example when ranking by brightness. |

Boxes are numbered by rank and coloured from red (lower) to yellow (higher).

---

## 7. Comparing two recordings

Use this to compare **any two processed recordings** in detail, for example one without and one with stimulation. It answers questions such as: *"After stimulation fewer cells respond, but do the responding cells shine more strongly?"*

### How to start it

- Double-click **`organoca_compare.bat`**, or
- press **Compare with another recording…** in the viewer (the current recording becomes A), or
- run `python -m organoca compare "<recording A>" "<recording B>"` to skip the window.

### The window

1. **Results folder:** where the processed recordings are (default `results`).
2. **A** and **B:** choose the two recordings. Each entry shows its condition, day and number of cells. A is the reference (e.g. without stimulation); B is compared with A (e.g. with stimulation). By default a control is chosen as A and a stimulated recording as B.
3. **Analysis settings for both:** both recordings are **re-analysed with the same event criteria**, taken from A's saved settings, B's, or the program defaults. The cells and outlines you saved are kept.
4. **Cells in the distributions:**
   - *responding cells only* (default) answers "how strongly do the cells that respond, respond?";
   - *all cells* includes silent cells too.

   The counts always use all cells.
5. **Compare** (about 10–30 s). The results appear in tabs and are saved to `results/comparisons/<A>__vs__<B>/`. **Open output folder** opens it.

### What is compared

**How many cells respond:**
- cells analysed, responding cells and fraction responding (with Fisher's exact test and odds ratio);
- events, events / cell / min, activity per cell, synchrony, network bursts, and the estimated false-event rate.

**How strongly the cells shine**, per cell, measured three ways:

| Measure | Meaning | When to trust it |
|---|---|---|
| **Peak ΔF/F0 (%)** | Largest rise relative to the cell's own baseline. | Always. It is independent of laser power, exposure and dye loading, so it is the main measure. |
| **Peak increase (counts)** | Largest rise above baseline, in camera counts (background-corrected). | Only if both recordings used **identical imaging settings**. |
| **Peak brightness / background** | Brightest moment of the cell relative to the background, (F − F<sub>bg</sub>) / F<sub>bg</sub>. | Largely independent of illumination, but affected by the camera offset. Treat it as supporting evidence. |

Plus: mean event ΔF/F0, baseline brightness (counts), events per cell, events / min, activity AUC, event duration (FWHM), baseline decline, and the amplitude of every single event.

For each measure you get:
- n, median and IQR for A and B;
- the **ratio of medians** (B / A);
- **Cliff's δ**: the effect size, from −1 (every A cell higher) to +1 (every B cell higher). |δ| < 0.15 is negligible, < 0.33 small, < 0.47 medium, and larger values are large;
- the **Mann–Whitney p**, Holm-corrected for the number of measures.

### Automatic checks

- **Imaging settings:** exposure, gain, binning, laser line and power, zoom and objective are read from both `.nd2` files. If they differ, you get a warning, and the absolute-brightness panels are marked *"not directly comparable"*.
- **Different saved analysis settings:** reported; both recordings are re-analysed with the same settings anyway.
- **Fewer than 5 responding cells** in a recording: warns that its distributions are unreliable.

> **Statistics note:** cell-level p-values compare the cells of *these two recordings*. Cells of one organoid are not independent samples of a condition. To conclude that a *condition* changes the response, compare several recordings per group (`organoca summarize`).

### Figures (`figures/`, PNG and PDF)

| File | Content |
|---|---|
| `compare_count_vs_intensity` | **Key figure:** fraction of responding cells next to the three brightness measures (violin + every cell, median and IQR, p and δ). |
| `compare_maps` | Both recordings side by side; responding cells coloured by peak ΔF/F0 on the **same colour scale**; silent cells outlined in grey. |
| `compare_traces` | Responding cells of A and of B (grey, with a black mean), and both means ± SEM overlaid. |
| `compare_distributions` | All ten per-cell measures as violins with statistics. |
| `compare_cumulative` | Cumulative distributions of the three brightness measures; a curve further to the right means brighter cells. |

### Tables

| File | Content |
|---|---|
| `comparison.xlsx` | Sheets: recordings, counts, cell statistics, all cells of A, all cells of B, notes (warnings), settings. |
| `comparison_counts.csv`, `comparison_cell_statistics.csv` | The two statistics tables. |
| `comparison_info.json` | Which recordings, options, analysis settings, imaging settings and warnings. |

---

## 8. Command-line reference

```text
python -m organoca run <folders or .nd2 files> [--out results] [options]
python -m organoca reanalyze <results folder> [analysis and ranking options]
python -m organoca summarize <results folder>
python -m organoca view [file.nd2] [--out results]
python -m organoca compare [A B] [--results results] [--settings-from A|B|default] [--cells responders|all] [--out folder]
python -m organoca --version
```

| Command | What it does |
|---|---|
| `run` | Full processing: reads each `.nd2`, detects outline and cells, measures, analyses, writes all outputs, then `summarize`. Saved `labels.tif` and `sample_mask.tif` are re-used unless you pass `--redetect`. |
| `reanalyze` | Re-runs only the analysis (section 6.3) and ranking (section 6.4) on the saved intensity matrices. Takes seconds per recording; the `.nd2` files aren't needed. |
| `summarize` | Rebuilds `recordings_summary.csv`, `group_statistics.csv` and the group figures, including corrections from `samples.csv`. |
| `view` | Opens the interactive viewer. Without a file, a file dialog opens. |
| `compare` | Compares two processed recordings (section 7). Without A and B, the comparison window opens. A and B can be result-folder names, result folders or the original `.nd2` files. |

Run `python -m organoca run --help` for every flag and its default.

---

## 9. Output files

### Per recording: `results/<recording name>/`

| File | Content |
|---|---|
| `results.xlsx` | Everything below as Excel sheets (summary, cells, top cells, events, raw intensity, ΔF/F0, parameters). |
| `raw_intensity.csv` | The **FIJI Multi-measure equivalent**: one row per time point, one column per cell, plus a `Background` column. |
| `dff_percent.csv` | ΔF/F0 (%) of every cell in every frame. |
| `cells.csv` | One row per cell: position, area, brightness (raw; background-corrected baseline and peak in counts; peak relative to background), QC, number of events, event rate, mean / max amplitude, FWHM, rise and decay time, AUC, SNR, baseline decline, responder yes/no. |
| `events.csv` | One row per detected event: cell, time, amplitude, prominence, SNR, FWHM, rise, decay, AUC. |
| `top_cells.csv` | The ranked cells shown as boxes. |
| `summary.json` | Recording-level numbers (see below). |
| `params.json` | The exact settings used, for reproducibility. |
| `labels.tif` | Final cell ROIs (inside the sample). This is a label image and opens in FIJI. |
| `labels_detected.tif` | All cells found by Cellpose, before the sample filter. |
| `sample_mask.tif`, `background_mask.tif` | Sample outline and background ROI. |
| `maps.npz`, `traces.npz`, `meta.json` | Internal data used by `reanalyze` and the viewer. |
| `figures/` | PNG (300 dpi) and vector PDF of each figure: <br>• `traces_responders`: grey traces of responding cells with a black mean <br>• `traces_all`: the same for all cells <br>• `raster`: heat map of all cells over time, with events <br>• `top_cells_overlay`: image with numbered boxes, the green sample outline and the orange background <br>• `top_cells_traces`: small traces of the top cells with their events |

### Group level: `results/`

| File | Content |
|---|---|
| `samples.csv` | Condition / day / sample per file. **Edit this to correct the grouping.** |
| `recordings_summary.csv` | One row per recording, with every summary metric. |
| `group_statistics.csv` | Control vs stimulated for each metric: n, mean ± SD, Hedges' g, Welch t-test p, Mann-Whitney p. With several days, also the effect adjusted for day (`metric ~ condition + day`). |
| `group_summary.pdf/png`, `group_summary_day<N>.pdf/png` | Bar charts (mean ± SD) with one dot per recording; marker shape = day. |
| `comparisons/<A>__vs__<B>/` | Results of `compare` (section 7). |

### Recording-level metrics

| Metric | Meaning |
|---|---|
| `n_cells`, `n_responders`, `fraction_responding` | Cells analysed (inside the sample, passing QC), how many had events, and their ratio. |
| `event_rate_per_min_all` | Mean events per cell per minute (all cells). |
| `mean_amplitude_pct` | Mean event amplitude (ΔF/F0 %) of the responders. |
| `mean_fwhm_s` | Mean event duration at half height. |
| `auc_pct_s_per_min` | Total event activity (area under the events) per cell per minute. |
| `synchrony_index` | Mean pairwise correlation of the responders' traces. |
| `n_network_bursts` | Moments when ≥ 20% of responders are active together. |
| `baseline_decline_pct` | Median % of the starting baseline lost by the end of the recording (bleaching + decay of any sustained response). |
| `est_fdr` | Estimated false-event rate. |
| `max_drift_px` | Largest sample drift that was corrected. |

---

## 10. How the numbers are computed

1. **Drift:** a rigid shift is estimated by phase correlation on 25-frame averages and corrected if it exceeds 1 px.
2. **Sample outline:** the mean image is log-scaled and blurred (9 µm) so single cells and dust disappear, then split into tissue and background with Otsu's method (an automatic brightness cut-off). Holes are filled and small separate pieces dropped.
3. **Cells:** Cellpose (cpsam model) runs on the mean image and on the peak-ΔF/F0 map; the results are merged. Cells with less than 50% of their area inside the sample are removed.
4. **Background ROI:** a band 5–60 µm outside the outline, minus cells and minus bright specks (above the median + 3 robust SD, grown by 5 px).
5. **Intensity matrix:** the mean intensity F of every cell in every frame. The background value is the **median** of the background ROI in that frame, which is robust to any remaining dust.
6. **Background subtraction:** F<sub>c</sub>(t) = F(t) − F<sub>bg</sub>(t).
7. **Baseline F0(t):** first a running 10th percentile over 30 s. It is then refined by a local straight-line fit (15 s) through the *quiet* frames only, with transients excluded by sigma clipping. This follows bleaching and slow decay without the lag of a plain running percentile.
8. **ΔF/F0** = (F<sub>c</sub> − F0) / F0. It is lightly smoothed (0.3 s) for event detection.
9. **Noise σ:** the SD of each cell's baseline, estimated by iterative sigma clipping, which removes transients. It includes slow baseline wobble, not just camera noise.
10. **Events:** a peak counts if all of these hold:
    - prominence ≥ k·σ
    - height ≥ the minimum amplitude, measured from the quiet baseline level
    - FWHM ≥ 0.5 s
    - at least 1 s from the previous peak
11. **False-event estimate:** the same detector is run on each mirrored trace; negative events can only be noise. FDR ≈ mirrored events / real events.
12. **Group statistics:** one value per recording; Welch t-test, Mann-Whitney U, Hedges' g, and an OLS model with day as a factor when there are several days.

---

## 11. Tips and troubleshooting

- **Too many or too few cells:** adjust *cell prob. threshold* first, then *flow threshold* (section 6.1).
- **Cells on dust or debris:** make sure *only cells inside the sample* is ticked, and tighten or edit the outline.
- **The outline misses part of the organoid:** set a lower *tightness* (e.g. −0.05), or paint the missing part into the *Sample outline* layer.
- **The false-event rate is above 5%:** raise *k × noise* or *min. amplitude*.
- **Obvious events are not detected:** check the dashed amplitude line in the trace plot, then lower *min. amplitude* or *k*, while watching the false-event rate.
- **Very large ΔF/F0 (hundreds of %):** usually a dim cell with a strong event. This is correct, but sensitive to the background. Check that the orange band lies in medium, and consider raising *QC: min. brightness vs bg*.
- **Stimulated recordings without a pre-stimulus baseline:** compare stimulated vs. control recordings (the default). For future experiments, a continuous recording (30–60 s baseline → add stimulus → continue) lets you use `--baseline window` and capture the onset of the response.
- **`CUDA not available`:** install the PyTorch build that matches your GPU (section 1), or pass `--cpu`.
- **Out of memory:** close other programs; each recording is loaded fully into RAM.

---

## 12. Acknowledgements

OrganoCa builds on:
- [Cellpose](https://github.com/MouseLand/cellpose) (Stringer et al., Nat Methods 2021; Pachitariu et al. 2025) for cell segmentation
- [napari](https://napari.org) for the viewer
- [nd2](https://github.com/tlambert03/nd2) for reading Nikon files
- scikit-image, SciPy, pandas, statsmodels and matplotlib

The event and background methods are standard calcium-imaging practice: ΔF/F0 with a running baseline, and noise-scaled peak detection.

---

## 13. How to cite

If OrganoCa contributed to a publication, thesis, poster or report, please cite it.

> Rafieyan S. (2026). *OrganoCa: automated calcium-imaging analysis of organoids* (version 0.2.0) [Computer software]. https://github.com/saeedrafieyan/OrganoCa
<!-- After the first Zenodo release, add: https://doi.org/10.5281/zenodo.XXXXXXX -->

- Always state the **version** you used (`organoca --version`), and cite the DOI of that version.
- On GitHub, **"Cite this repository"** in the right-hand sidebar gives the citation in APA or BibTeX; it comes from [`CITATION.cff`](CITATION.cff).
- For the Methods section, the per-recording `params.json` records every setting used.
- Please also cite the tools OrganoCa builds on, especially **Cellpose** (Stringer et al., *Nat Methods* 2021; Pachitariu et al., *Nat Methods* 2025) and **napari**.

## 14. Versions

OrganoCa uses [Semantic Versioning](https://semver.org) (MAJOR.MINOR.PATCH):
- **MAJOR:** changes that can alter results or break existing workflows.
- **MINOR:** new features.
- **PATCH:** bug fixes.

Each release is a git tag (`v0.1.0`, …) with a GitHub Release. Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## 15. License

OrganoCa is released under the **Apache License 2.0**; see [`LICENSE`](LICENSE).

You may use, modify and redistribute it, including commercially. If you redistribute OrganoCa or software derived from it, you must:
- keep the copyright notice and the licence;
- keep the [`NOTICE`](NOTICE) file and show its attribution;
- state any changes you made.

The software is provided "as is", without warranty.

Copyright 2026 Saeed Rafieyan ([ORCID 0000-0002-3018-3683](https://orcid.org/0000-0002-3018-3683)), Institute of Physical Chemistry, Polish Academy of Sciences.
