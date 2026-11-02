# OrganoCa

**Automated calcium-imaging analysis of organoids (Fluo-4, Nikon `.nd2`).**

![version](https://img.shields.io/badge/version-0.4.1-blue) ![license](https://img.shields.io/badge/license-Apache--2.0-green)
<!-- After the first Zenodo release, add the DOI badge Zenodo gives you here -->

> **Using OrganoCa in your research? Please cite it** (see [How to cite](#15-how-to-cite)).

OrganoCa automates the usual manual FIJI workflow, and does it for **every cell in the field** instead of a few hand-drawn ROIs:

1. Draw ROIs on cells and on a background area.
2. Run Multi-measure.
3. Subtract background.
4. Compute ΔF/F (ΔF/Fmin or ΔF/F0).
5. Count the responding cells.

Give it a folder: it analyses every recording in every sub-folder, treats each sub-folder as a group, and compares the groups. You get ΔF/Fmin traces, fraction of responding cells (%), brightness change, statistics and Excel workbooks. Everything happens in **one window**, where you can also inspect and correct every recording.

```
data folder (sub-folders = groups)
  → for every .nd2: drift correction → activity maps → organoid outline → cells (Cellpose)
    → background ROI (medium around the organoid) → intensity of every cell in every frame
    → background subtraction → ΔF/F → event (peak) detection → per-cell and per-recording results
  → group comparisons: ΔF/Fmin traces, fraction responding (%), brightness change, statistics, Excel
```

---

## Contents

1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [Organising your data: folders are groups](#3-organising-your-data-folders-are-groups)
4. [Recommended workflow](#4-recommended-workflow)
5. [The OrganoCa window](#5-the-organoca-window)
6. [All options explained](#6-all-options-explained)
7. [Group comparisons and plots](#7-group-comparisons-and-plots)
8. [Comparing two recordings in detail](#8-comparing-two-recordings-in-detail)
9. [Command-line reference](#9-command-line-reference)
10. [Output files](#10-output-files)
11. [How the numbers are computed](#11-how-the-numbers-are-computed)
12. [Speed](#12-speed)
13. [Tips and troubleshooting](#13-tips-and-troubleshooting)
14. [Acknowledgements](#14-acknowledgements)
15. [How to cite](#15-how-to-cite)
16. [Versions](#16-versions)
17. [License](#17-license)

---

## 1. Installation

Tested on Windows 11 with Python 3.12 and an NVIDIA RTX 50-series GPU. A GPU is optional, but it makes the analysis about 5× faster.

**Hardware:** each recording is loaded fully into memory. A recording of 1000 frames at 1920×1200 is about 4.5 GB; long ones can be 15 GB. Use at least 32 GB of RAM; 64 GB or more is comfortable.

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

1. Double-click **`OrganoCa.bat`**. The OrganoCa window opens, with the **Project** tab on the right.
2. **data → Browse…** and choose your data folder (for example `D:\Experiment`). The tree shows every group (sub-folder) and recording.
3. Press **Analyse new recordings**. A progress bar shows each recording. When all are done, the groups are compared automatically.
4. The comparisons appear in the **Plots** panel at the bottom, as figures plus their tables. They are saved to `<data folder>\OrganoCa_results\group_comparisons\`, each with an Excel workbook.
5. Double-click any recording in the tree to inspect or correct it in the **Recording** tab. Use **Compare & plots** to make other comparisons and plots.

Without the window:

| What | Windows (double-click) | Command line |
|---|---|---|
| Open the OrganoCa window | `OrganoCa.bat` (or drag a data folder onto it) | `.venv/Scripts/python.exe -m organoca` |
| Analyse a whole folder and compare its groups | drag the folder onto `organoca_run_all.bat` | `.venv/Scripts/python.exe -m organoca run "D:/Experiment"` |
| Group comparisons again (e.g. other plots) | – | `.venv/Scripts/python.exe -m organoca groups "D:/Experiment/OrganoCa_results"` |
| Re-analyse with new event criteria (seconds) | – | `.venv/Scripts/python.exe -m organoca reanalyze "D:/Experiment/OrganoCa_results" --k-sigma 6` |

Recordings that were already analysed are skipped, so adding new files to the folder and running again only processes the new ones.

---

## 3. Organising your data: folders are groups

Each sub-folder of the data folder is a **group**. Example:

```
D:\Experiment\
  d14_organoids\
    WITH STIMULATION\ACh\*.nd2          → group "d14_organoids / WITH STIMULATION"
    WITHOUT STIMULATION\*.nd2           → group "d14_organoids / WITHOUT STIMULATION"
  d50_organoids\
    WITH STIMULATION\*.nd2              → group "d50… / WITH STIMULATION"
    WITHOUT STIMULATION\*.nd2           → group "d50… / WITHOUT STIMULATION"
```

**Group level:** how many folder levels below the data folder define a group. With *automatic* (the default), level 2 is used whenever every recording is at least two folders deep (day folder / condition folder); otherwise level 1. Deeper folders, such as `ACh\` above, belong to their group. You can change the level in the Project tab (*group = folder level*) or with `--group-level`.

**Leaving recordings out:** untick a recording in the Project tree. It is then skipped by the analysis and left out of every comparison (stored in `organoca_project.json`).

**Results** go to `<data folder>\OrganoCa_results\` by default, with the same sub-folders as the data folder. Files with the same name in different folders therefore never overwrite each other. You can choose another results folder.

OrganoCa also reads condition, day and sample from the names (`with/without stimulation`, `ACh`, `d14`, `DAY50`, leading number = sample). This is used for an extra Control-vs-ACh summary, and you can correct it in `samples.csv`. The group comparisons themselves only use the folders.

---

## 4. Recommended workflow

1. **Analyse everything once** with the default settings: **Analyse new recordings**.
2. **Check two or three recordings of each group** (double-click them in the tree):
   - Is the **green outline** around the organoid(s), with debris and dust outside it?
   - Is the **orange background band** in the medium and not on tissue?
   - Are the cells outlined sensibly?

   Fix what's needed (section 5) and press **Save**. Saved cells and outlines are kept when you run the analysis again.
3. **Choose the event criteria** (Recording tab, section 3) on those recordings. Watch the *estimated false-event rate* in the summary box and keep it below about 5–10%.
4. **Apply the same criteria to all recordings:** press **Apply criteria to all** in the Project tab. It takes seconds per recording and compares the groups again. The same criteria for every recording is essential for a fair comparison.
5. **Read and make the comparisons** in *Compare & plots* and *Plots* (section 7).

> **The experimental unit is the recording (organoid), not the cell.** Group statistics use one value per recording; pooling all cells would inflate significance. Pooled-cell tests are reported only as a description.

---

## 5. The OrganoCa window

One window holds everything. Tabs on the right side switch between the project, the open recording and the comparisons; the panels at the bottom show traces, the top cells and the plots.

| Area | Content |
|---|---|
| **Centre** | The open recording. Scroll to zoom, drag to pan, and use the **time slider** under the image to move through the movie (▶ plays it). |
| **Left: layer list / layer controls** | Show or hide layers (eye icon); paint, erase and fill tools for the editable layers. |
| **Right: Project** | Data and results folders, group level, **Analyse new recordings**, **Re-process all**, **Apply criteria to all**, **Cancel**, a progress bar, and the tree of groups and recordings (status, cells, responding %). Double-click a recording to open it; untick to leave it out. **Show log** shows the details of the analysis. |
| **Right: Recording** | Settings of the open recording (section 6), a live **summary box**, **Save**, and **Compare with another recording…** |
| **Right: Compare & plots** | Choose groups (tick 2 or more) or two recordings, the normalisation (ΔF/Fmin or ΔF/F0) and which plots to draw. Then **Generate**, or **All standard comparisons** (section 7). |
| **Bottom: Traces** | Selected cell's ΔF/F0 with its events (▼) and the amplitude threshold (dashed); all responding cells in grey with their mean in black. The blue line marks the movie frame. |
| **Bottom: Top cells** | The ranked cells. Click a row to zoom to that cell. |
| **Bottom: Plots** | Every comparison, new or saved (choose it at the top): a **Tables** tab (groups, statistics, recordings) and one tab per figure. **Open folder** and **Open Excel** open the saved files. |

Drag a tab's title bar to rearrange the panels, or double-click it to undock it into its own window.

### Layers of the open recording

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

- **Open a recording:** double-click it in the Project tree. An analysed recording opens in about 10 s; one that hasn't been analysed yet is processed first.
- **Look at a cell:** click it in the image, or its row in *Top cells*.
- **Fix cells:**
  1. Select the **Cells** layer.
  2. To add a cell, click **new** next to *label* and paint.
  3. To remove a cell, use the eraser, or the fill bucket with label 0.
  4. Press **Measure cells**.
- **Fix the sample outline:** change *outline smoothing*, *tightness* or *ignore pieces smaller than*, and press **Auto outline**. Or paint the *Sample outline* layer (label 1 / erase) and press **Apply outline / background**.
- **Change the event criteria or ranking:** just change the value; the recording updates immediately. Use **Apply criteria to all** (Project tab) to use them everywhere.
- **Save:** writes the tables and figures of this recording and updates the Project tree.

Useful napari shortcuts:
- `1` eraser, `2` paint, `4` fill, `5` pick a label, `6` pan/zoom (when a labels layer is selected)
- `[` / `]` smaller / larger brush
- `Ctrl+Z` undo

---

## 6. All options explained

These options are in the **Recording** tab. The analysis buttons in the Project tab use the values shown there for all recordings.

Sections 1 and 2 decide **which pixels are measured**, so changing them re-measures the recording (a few seconds). Sections 3 and 4 only re-analyse the saved measurements, so they update **instantly**. The command-line flag for each option is given in brackets.

### 6.1 Cell detection (Cellpose)

Finds the cell outlines. [Cellpose](https://github.com/MouseLand/cellpose) is a deep-learning cell-outlining tool.

| Option | Default | What it does | When to change it |
|---|---|---|---|
| **Flow threshold** (`--flow-threshold`) | 0.8 | How strictly Cellpose checks that a detected shape is cell-like. Higher accepts more irregular shapes, giving more cells. Lower is stricter. | Raise it (1.0–1.5) if elongated or irregular neurons are missed. Lower it (0.4) if patches of background are detected as cells. |
| **Cell prob. threshold** (`--cellprob-threshold`) | −3 | How confident Cellpose must be that a pixel belongs to a cell. Lower counts more pixels as cell, giving more and larger cells, including dim ones. | Lower it (−4 to −6) if dim cells are missed. Raise it (−1 to 0) if outlines are too large or bleed into the background. |
| **Cell diameter** (`--diameter-um`) | 0 = automatic | Expected cell size in µm. *Automatic* uses Cellpose's own estimate for fine pixels (20×, < 0.45 µm/pixel) and assumes ~12 µm cells for coarse pixels (10×, binned). | Set it if cells are consistently split in two (value too small) or merged (value too large). |
| **Mean image** (`--sources mean`) | on | Detects cells on the average image, which finds **every** dye-loaded cell, including silent ones. | Keep it on. Silent cells are needed to calculate the *fraction responding* correctly. |
| **Peak ΔF/F0 map** (`--sources dff_max`) | on | Also detects cells on the activity map, which catches cells that were active but look dim on average. They are added only if they don't overlap a cell already found. | Turn it off if it adds noisy fragments. |

Buttons:
- **Detect cells:** runs Cellpose again. This replaces the current cells, so manual edits are lost.
- **Measure cells:** use this after editing cells by hand.

Also available on the command line:
- `--method classic`: a non-deep-learning fallback.
- `--cpu`: no GPU.
- `--redetect`: ignore saved cells and outlines.

Size limits of 20–2000 µm² are applied to all detections.

### 6.2 Sample outline and background

| Option | Default | What it does | When to change it |
|---|---|---|---|
| **Only cells inside the sample** (`--whole-field` turns it off) | on | Keeps only cells with at least half their area inside the green outline, which ignores dust, debris and floating cells. | Untick it to analyse the whole field; the excluded cells come back. |
| **Outline smoothing** (`--sample-smooth-um`) | 9 µm | How strongly the image is blurred before the organoid is found. Larger gives a smoother outline. | Larger if the outline is ragged or includes debris; smaller if it cuts off real edges. |
| **Outline tightness** (`--sample-offset`) | 0.00 | Shifts the brightness cut-off. Above 0 makes the outline tighter, below 0 looser. | Use small steps (±0.02–0.1), then press **Auto outline**. |
| **Ignore pieces smaller than** (`--sample-min-piece`) | 10 % | Separate pieces of tissue smaller than this percentage of the largest piece are ignored. Several organoids in one field are all kept as long as they are big enough. | Raise it to keep only the main organoid; lower it to keep small fragments. |
| **Background ROI** (`--bg-mode`) | medium around the sample | *Medium around the sample* (`near_sample`): a band of medium next to the organoid(s), with cells and bright specks removed. *Darkest cell-free area* (`darkest`): the darkest 5% of the field away from cells. | Use *darkest* only if the organoid fills the field. It is also used automatically when there is too little medium in view. |
| **Band from sample edge / to** (`--bg-inner-um`, `--bg-outer-um`) | 5 – 60 µm | Where the background band sits. The 5 µm gap avoids the glowing edge of the tissue; the 60 µm limit keeps it close to the organoid and away from the darker image corners. | Widen it if the band is very thin or mostly dust; move it outward if it touches tissue. |

Buttons:
- **Auto outline:** re-detects the outline with the settings above.
- **Apply outline / background:** uses the outline as you edited it by hand.

### 6.3 Signal and event criteria

| Option | Default | What it does |
|---|---|---|
| **Background** (`--background`) | global | *global*: subtracts the orange background ROI, frame by frame (FIJI protocol step 17). *local*: subtracts 0.7 × a ring around each cell instead, for dense tissue. *none*: no subtraction. |
| **Baseline F0** (`--baseline`) | rolling | *rolling*: a smooth curve through the quiet (non-transient) frames of each cell; it follows photobleaching and slow drift, has no steps and does not climb into long responses (recommended for event detection). *min*: the cell's lowest value (FIJI protocol step 18). *percentile*: one low value for the whole recording. *window*: the mean over a chosen time period (e.g. before stimulation). |
| **Rolling window** (`--baseline-window-s`) | 30 s | Changes slower than this are treated as baseline (bleaching), faster ones as signal. It must be longer than your longest events. |
| **Percentile** (`--baseline-percentile`) | 10 % | Starting point of *rolling*; the value of *percentile*. |
| **Window from / to** (`--baseline-t0`, `--baseline-t1`) | 0 – 10 s | Only for *window*. |
| **Smoothing** (`--smooth-method`, `--smooth-s`) | Savitzky–Golay, 0.7 s | Mild smoothing before baseline and event detection. It removes frame-to-frame camera noise but, unlike a moving average, keeps the height and timing of fast transients. *gaussian* and *mean* (moving average) are also available. |
| **Background smoothing** (`--bg-smooth-s`) | 2 s | The background changes slowly; smoothing it keeps its noise out of every cell. 0 = off. |
| **Event SNR, k × noise** (`--k-sigma`) | 5 SD | The event amplitude (ΔF/F0 at the peak) must be at least k times the cell's **baseline noise SD** (SNR = ΔF<sub>max</sub> / σ<sub>baseline</sub>). The noise is measured in each cell's quiet frames (on the lightly smoothed trace, like the amplitude), slow fluctuations included, and follows its baseline: when a dim cell bleaches, its ΔF/F0 noise rises and so does its threshold. Higher is stricter. |
| **Min. event amplitude** (`--min-amplitude`) | 10 % | The minimum peak height in ΔF/F0, whatever the noise. |
| **Min. prominence** (`--min-prominence`, `--k-prominence`) | 15 % and 3 SD | How far the peak must stand out from the dips on either side: at least 15 % ΔF/F0 **and** 3× the baseline noise. Removes small baseline fluctuations and ripples. |
| **Fall between events** (`--min-rel-prominence`) | 50 % | Between two events the signal must fall back by at least half of the peak (dips are measured on a 1-s average, so a single noisy frame does not count). Shoulders, ripples and jitter on the crest or the decay of one transient are therefore not counted as extra events, while separate oscillations are. Spikes riding on a sustained elevation count when the dip between them is itself large (≥ 22.5 % and ≥ 8 SD). After a peak, the recorded intensity itself must also fall back by half of its rise, so a step that never comes down (a focus or ROI shift) is not an event. |
| **Min. event width, FWHM** (`--min-width-s`) | 1 s | Rejects single-frame spikes and camera noise. Fluo-4 transients in these cells last seconds: of the clear events (SNR ≥ 8) in the test data, fewer than 1 % are shorter than 1 s. |
| **Min. time between events** (`--min-distance-s`) | 2 s | Of two peaks closer than this, only the higher one is kept. |
| **Ignore start / end** (`--edge-s`) | 1 s | Peaks this close to the start or end of the recording are ignored (shutter and edge artefacts). A peak whose rise started before the recording is still detected if at least 15 % and a third of its rise were recorded; a peak whose fall continues after the recording if at least 15 % of its fall was recorded; such events are marked in `events.csv` (`cut_by_recording`). A trace that is only decaying from the start (no rise recorded) has no event. |
| **Responder: min. events** (`--min-events`) | 1 | Events a cell needs to count as *responding*. |
| **QC: cells at the image border** | always | Cells touching the edge of the image are excluded: they are partly outside the field and move in and out with drift. |
| **QC: cells at background level** | always | Cells whose (smoothed, background-corrected) intensity falls to the background level at any time are excluded: their ΔF/F0 would be meaningless (−100 % or below). |
| **QC: min. baseline SNR** (`--min-baseline-snr`) | 10 | A cell's background-corrected baseline must be at least 10× its own frame-to-frame noise. Cells only a few counts above the background are excluded: for them, a one-count error in the background changes ΔF/F0 by tens of percent, and their noise is as large as real responses. Independent of the camera offset. |
| **QC: min. brightness vs bg** (`--min-contrast`) | 0 = off | Optional: the cell must be this percentage brighter than the background. It depends on the camera offset, which differs between camera settings (e.g. 10× binned recordings have an offset of ~800 counts), so it is off by default. |

**How to judge these settings:** the summary box shows the **estimated false-event rate**. The whole analysis, baseline included, is run on upside-down copies of the traces of the cells without events (2 × median − F). Calcium signals only go up, so anything found there comes from noise or artefacts (movement, focus), and the same sources make false events in the right-way-up traces as well; the rate per cell is scaled to all cells. Keep it low (below about 5–10 %). A high value means that the events of that recording cannot be told apart from its noise. The estimate is conservative: real negative-going signals (a cell that dims, a slow dip) also count as false events, so a few such cells can raise it; `est_false_responders` in `summary.json` gives the same estimate per cell, which is less sensitive to them. In the trace plot of a cell, the dashed orange line is its SNR threshold (k × noise).

### 6.4 Top cells (boxes)

Only controls which cells are boxed and listed. It does **not** change any statistics.

| Option | What it does |
|---|---|
| **Rank by** (`--rank-by`) | Default: **signal-to-noise** (largest event amplitude / baseline noise SD), so clean, clear responses come first and noisy cells cannot reach the top by chance. Also: highest peak amplitude, most peaks, highest event rate, largest total activity (AUC), highest mean amplitude, highest max ΔF/F0, brightest, largest absolute brightness increase, brightest peak relative to background, or largest baseline decline. |
| **Only cells with value ≥** (`--min-value`) | A threshold in the unit of the chosen measure. |
| **Show top N** (`--top-n`) | How many boxes; 0 means all cells that pass. |
| **Responders only** | Rank only responding cells. |

---

## 7. Group comparisons and plots

### Automatic comparisons

After every analysis, and with **All standard comparisons**, OrganoCa compares:

1. **The groups inside each folder.** For example *d14: WITHOUT vs WITH STIMULATION*, and the same for d50.
2. **Groups with the same name across folders.** For example *WITH STIMULATION: d14 vs d50*, and *WITHOUT STIMULATION: d14 vs d50*.
3. **All groups together**, as one overview.

Each comparison is saved in `OrganoCa_results\group_comparisons\<name>\`, with a `comparison.xlsx` workbook and a `figures\` folder (PNG and PDF). `group_comparisons\index.csv` lists all comparisons with their key numbers.

### Your own comparisons (Compare & plots tab)

1. **Groups:** tick 2 or more groups, in any combination (e.g. d14 WITH, d50 WITH and d50 WITHOUT). Or choose **two recordings** for the detailed cell-by-cell comparison (section 8).
2. **Normalisation:**
   - **ΔF/Fmin** = (F − Fmin) / Fmin, as in the FIJI protocol. F is background-corrected; Fmin is the cell's lowest intensity, taken robustly as the 1st percentile of the lightly smoothed trace.
   - **ΔF/F0**: relative to the bleach-following baseline used for event detection.
3. **Plots:** tick the ones you want (below).
4. **Name** (optional) and **Generate**. The result opens in the *Plots* panel.

### Plots

| Plot | File | Content |
|---|---|---|
| **ΔF/F traces** | `traces_dF_Fmin` | One panel per group: every responding cell in grey and their mean in black. Plus an overlay of the group means ± SEM (mean of the recordings' means, SEM across recordings). Means are drawn only where all recordings of the group have data, so they do not jump where a shorter recording ends. If a few very bright cells go beyond the scale, the panel says where it is cut. |
| **Fraction of responding cells (%)** | `fraction_responding` | Bar = mean of the recordings ± SD (the lower SD bar ends at 0), dot = one recording, n = number of recordings; uncorrected Welch p for two groups. |
| **Relative brightness change** | `brightness_change` | Mean peak ΔF/F of the responding cells: each cell at its highest event, averaged per recording. Bars and dots as above; n counts only recordings with responding cells. |
| **Overview** | `overview` | Brightness change and fraction responding side by side. |
| **Cells** | `cells_peak` | Peak ΔF/F of every responding cell, pooled per group (dots, median line, and a violin for groups of 5 or more cells). The pooled-cell p is descriptive only. |
| **Cumulative** | `cumulative` | Cumulative distribution of the cells' peaks; further right means brighter. |
| **Event rate** | `event_rate` | Events per cell per minute, per recording. |
| **Activity** | `activity_auc` | Area under the events per cell per minute, per recording. |

### The Excel workbook (`comparison.xlsx`)

| Sheet | Content |
|---|---|
| `overview` | Groups and their short labels, normalisation, notes, OrganoCa version. |
| `group_summary` | Per group: number of recordings, cells and responders; mean, SD and SEM of fraction responding (%), brightness change, event rate, activity and number of cells. |
| `statistics` | Every pair of groups. Recording level (main): Welch t-test and Mann–Whitney p, Holm-corrected across pairs, Hedges' g. Pooled cells (descriptive): Fisher's exact test for the fraction, Mann–Whitney + Cliff's δ for the peaks. |
| `recordings` | One row per recording: group, cells, responders, fraction (%), mean / median peak ΔF/Fmin and ΔF/F0, event rate, AUC, synchrony, false-event rate, imaging settings. |
| `cells` | Every analysed cell of every recording: group, recording, responder, peak ΔF/Fmin, max ΔF/Fmin, peak ΔF/F0, events, brightness, position. |
| `mean_traces` | Time and group-mean ΔF/F ± SEM, ready for your own plots. |
| `settings` | The event criteria used. |

### Checks and notes shown with every comparison

- **Imaging settings** (objective, zoom, pixel size, exposure, gain, laser power) are read from the `.nd2` files. If they differ between the compared recordings (e.g. 10× vs 20×), a note says so. Absolute intensities cannot be compared; fractions and ΔF/F are less affected, but dimmer or binned recordings can detect fewer responding cells.
- **Fewer than 3 recordings in a group:** the group statistics are flagged as not meaningful.
- **ΔF/Fmin and bleaching:** photobleaching or a decaying response raises ΔF/Fmin early in a recording, because Fmin is the cell's lowest point. If the traces slope downwards, also look at ΔF/F0.

---

## 8. Comparing two recordings in detail

In *Compare & plots*, choose **Two recordings**, then A and B, and press **Generate**. You can also press **Compare with another recording…** in the Recording tab. It answers *"fewer cells respond, but do the responding cells shine more strongly?"* cell by cell:

- **How many respond:** cells, responders, fraction (Fisher's exact test), events, event rate, synchrony.
- **How strongly**, per cell, in three ways:
  - **Peak ΔF/F0:** always valid.
  - **Absolute peak increase in camera counts:** only valid with identical imaging settings, and checked automatically.
  - **Peak brightness relative to background.**

  Plus seven more measures. Each comes with medians, the median ratio, Cliff's δ and a Holm-corrected Mann–Whitney p.
- **Figures:** count vs intensity, both organoids with cells coloured on the same scale, traces, distributions, cumulative distributions.
- Saved to `OrganoCa_results\comparisons\<A>__vs__<B>\` (Excel + figures).

The cell-level p-values describe these two recordings only; to conclude about conditions, use the group comparisons.

---

## 9. Command-line reference

```text
python -m organoca                                   open the OrganoCa window
python -m organoca gui ["D:/data"] [--results folder]
python -m organoca run <data folder> [--out folder] [--force] [--group-level N] [--no-compare] [options]
python -m organoca reanalyze <results folder> [event and ranking options]
python -m organoca groups <results folder> [--groups "g1" "g2" ...] [--norm fmin|f0] [--plots ...] [--name ...] [--list]
python -m organoca compare <A> <B> [--results folder]
python -m organoca summarize <results folder>
python -m organoca --version
```

| Command | What it does |
|---|---|
| `run` | Analyses every `.nd2` below the data folder that hasn't been analysed yet (`--force`: all again), writes the results, the summaries and the automatic group comparisons. Saved cells and outlines are re-used unless `--redetect`. |
| `reanalyze` | Re-runs the event analysis and ranking on the saved intensities (seconds per recording), then the group comparisons. |
| `groups` | Group comparisons: all standard ones, or the groups you list (`--list` shows the group names). `--plots` takes the plot keys `traces fraction brightness overview cells cumulative event_rate auc`. |
| `compare` | The detailed comparison of two recordings (section 8). |
| `summarize` | Rebuilds `recordings_summary.csv` and the Control-vs-ACh summary. |

Run `python -m organoca run --help` for every flag and its default.

---

## 10. Output files

```
OrganoCa_results\
  organoca_project.json        data folder, group level, recordings left out
  samples.csv                  condition / day / sample read from the names (editable)
  recordings_summary.csv       one row per recording, every summary measure
  condition_summary.*, condition_statistics.csv   Control vs ACh by name (if both are present)
  group_comparisons\
    index.csv                  all comparisons and their key numbers
    <comparison name>\comparison.xlsx, comparison_info.json, figures\*.png|pdf
  comparisons\<A>__vs__<B>\    detailed two-recording comparisons
  <same sub-folders as the data folder>\<recording>\   per recording (below)
```

### Per recording

| File | Content |
|---|---|
| `results.xlsx` | Summary, cells, top cells, events, raw intensity, ΔF/F0, parameters. |
| `raw_intensity.csv` | The **FIJI Multi-measure equivalent**: one row per time point, one column per cell, plus `Background`. |
| `dff_percent.csv` | ΔF/F0 (%) of every cell in every frame. |
| `cells.csv` | One row per cell: position, area, brightness, baseline SNR, QC, events, event rate, amplitudes, FWHM, rise/decay, AUC, SNR, baseline decline, responder yes/no. |
| `events.csv` | One row per detected event. |
| `top_cells.csv` | The ranked cells shown as boxes. |
| `summary.json`, `params.json` | Recording-level numbers and the exact settings used. |
| `labels.tif`, `labels_detected.tif` | Final cell ROIs (inside the sample) and all Cellpose detections; label images that open in FIJI. |
| `sample_mask.tif`, `background_mask.tif` | Sample outline and background ROI. |
| `maps.npz`, `traces.npz`, `meta.json` | Internal data for re-analysis and the viewer. |
| `figures\` | `traces_responders`, `traces_all`, `raster`, `top_cells_overlay` (boxes, green outline, orange background), `top_cells_traces`. |

In every figure, each axis starts and ends on a labelled value and covers all the data; raster colour bars show arrows where values go beyond the scale.

---

## 11. How the numbers are computed

1. **Drift:** rigid shift by phase correlation on block averages, corrected if it exceeds 1 px.
2. **Activity maps** (mean, SD, peak ΔF/F0, local correlation) on images binned to about 0.6 µm per pixel (2×2 at 20×, none at 10×).
3. **Sample outline:** the mean image is log-scaled, uneven illumination and glow are removed by subtracting a very smooth (150 µm) version, the image is blurred (9 µm) and split into tissue and background with Otsu's method. Holes are filled; pieces smaller than 10% of the largest are dropped.
4. **Cells:** Cellpose (cpsam) on the mean image and on the peak-ΔF/F0 map, merged; for coarse pixels with a ~12 µm size hint. Cells with less than half of their area inside the sample are removed.
5. **Background ROI:** a band 5–60 µm outside the outline, minus cells and bright specks (above the median + 3 robust SD).
6. **Intensity matrix:** the mean intensity F of every cell in every frame. The background is the **interquartile mean** of the background ROI in each frame (the mean of its middle 50 % of pixels): as robust to dust as the median, but not rounded to whole camera counts. It is smoothed over 2 s.
7. **Background subtraction:** F<sub>c</sub>(t) = F(t) − F<sub>bg</sub>(t), then F<sub>s</sub> = F<sub>c</sub> smoothed with a Savitzky–Golay filter (0.7 s, 2nd order).
8. **QC:** the baseline of F<sub>c</sub> must be at least 10× its frame-to-frame noise; cells touching the image border, and cells whose smoothed intensity falls to the background level, are excluded.
9. **ΔF/F0 for event detection:** F0(t) is a smooth curve (Whittaker smoother, cut-off 30 s) fitted only through the quiet frames. Frames belonging to a transient (a run above the baseline + 1 SD that reaches + 4 SD) and 0.3 s around them are left out and bridged smoothly, so F0 follows bleaching without steps and does not follow oscillations or long responses. The curve is fitted coarse to fine (cut-off 90 → 60 → 30 s), so responses longer than 30 s are still recognised. At the start or end of a trace without quiet frames it is not extrapolated upwards in time. F0 is then centred in the noise of the quiet frames.
10. **Noise σ<sub>baseline</sub>(t), per cell, self-consistently:** starting from the frame-to-frame noise, the quiet frames are found, their most frequent value (half-sample mode) is the centre, and the noise SD is the root-mean-square of the quiet frames below that centre (calcium signals only go up, so this part is pure noise, slow and correlated fluctuations included); repeated until the SD no longer changes. A dim cell with slowly wandering noise therefore gets its full noise, so its wandering is not counted as events; a cell that oscillates all the time keeps the noise of its troughs, so its oscillations are counted. σ<sub>baseline</sub>(t) = SD / F0(t). Amplitude and noise are both measured on the lightly smoothed trace.
11. **Events:** a peak of ΔF/F0 with amplitude ≥ 5 σ<sub>baseline</sub> (SNR) and ≥ 10 %, prominence ≥ 15 % and ≥ 3 σ<sub>baseline</sub> (dips on a 1-s average), prominence ≥ 50 % of the amplitude (the signal falls at least halfway between two events) unless the dip itself is ≥ 22.5 % and ≥ 8 σ, a fall of the recorded intensity of ≥ 50 % of the rise (over the 10 s before the peak), FWHM ≥ 1 s, ≥ 2 s from a higher peak, not within 1 s of the start or end; a peak whose rise started before the recording needs a recorded rise ≥ 15 % and ≥ a third of its amplitude, a peak whose fall is cut by the end needs a recorded fall ≥ 15 % and ≥ 3 σ (a ramp or a level still rising when the recording ends is not an event). With the baselines *min*, *percentile* and *window*, events are measured from the centre of the baseline noise. **Responder:** at least one event. **SNR of a cell:** its largest event amplitude / σ<sub>baseline</sub>.
12. **False-event estimate:** the complete analysis on upside-down copies (2 × median − F<sub>c</sub>) of the cells without events; the number of events found there per cell × the number of cells.
13. **ΔF/Fmin** (group plots): (F<sub>s</sub> − Fmin)/Fmin, where F<sub>s</sub> is the smoothed background-corrected trace and Fmin is its 1st percentile. **Peak ΔF/Fmin** of a cell is its value at the cell's highest event.
14. **Group statistics:** one value per recording; Welch t-test, Mann–Whitney U, Hedges' g, Holm correction across group pairs. Pooled cells: Fisher's exact test, Mann–Whitney U and Cliff's δ.

---

## 12. Speed

With a CUDA GPU, the activity maps, the cell measurements and Cellpose run on the GPU. In batch runs, the next file is read while the current one is processed, and tables and figures are written by background processes.

Typical times on an RTX 50-series GPU:

| Recording | Before (v0.2) | Now |
|---|---|---|
| 1000 frames, 1920×1200 (20×) | ~110 s | ~10–15 s |
| 3000 frames, 1920×1200 (10×, 13 GB) | – | ~45 s |
| 1200 frames, 600×960 (10×, binned) | – | ~10 s |

A folder of 17 recordings (66 GB) is analysed in about 5 minutes. Without a GPU, everything still works, about 5× slower.

---

## 13. Tips and troubleshooting

- **Too many or too few cells:** adjust *cell prob. threshold* first, then *flow threshold*.
- **Cells on dust or debris:** keep *only cells inside the sample* ticked; tighten or edit the outline, or raise *ignore pieces smaller than*.
- **The outline misses part of the organoid:** lower the *tightness* (e.g. −0.05) or paint the missing part.
- **The false-event rate is high:** raise *event SNR (k)* or *min. prominence*. Low-magnification, binned recordings of dim cells over a high camera offset can be too noisy for single-cell events; in that case the low number of responders is a limit of the recording, not of the analysis.
- **Known limits:** a slow rise that stays up (a sustained response, or a rise that is still going on when the recording ends) is not counted as an event, because no peak is recorded; neither is a peak in the last seconds whose fall is not yet 15 %; cells that oscillate continuously in a very noisy trace can get a noise estimate that is too high and lose events.
- **One transient is marked several times:** raise *fall between events* or *min. time between events*.
- **Obvious events are not detected:** lower *min. prominence* or *event SNR*, while watching the false-event rate. Small oscillations (below 15 % ΔF/F0) are ignored on purpose with the default settings.
- **Very large ΔF/F (hundreds of %):** usually a dim cell with a strong event; check that the orange band lies in medium.
- **ΔF/Fmin traces slope downwards:** photobleaching or a decaying response; compare with ΔF/F0.
- **Stimulated recordings without a pre-stimulus baseline:** compare stimulated vs control recordings (the groups). A continuous recording (30–60 s baseline → stimulus → continue) would allow `--baseline window`.
- **`CUDA not available`:** install the PyTorch build that matches your GPU, or pass `--cpu`.
- **Out of memory:** close other programs. Very long recordings need RAM of about 3× their file size.
- **The window doesn't open:** see `%USERPROFILE%\.organoca.log`.

---

## 14. Acknowledgements

OrganoCa builds on:
- [Cellpose](https://github.com/MouseLand/cellpose) (Stringer et al., Nat Methods 2021; Pachitariu et al. 2025) for cell segmentation
- [napari](https://napari.org) for the viewer
- [nd2](https://github.com/tlambert03/nd2) for reading Nikon files
- PyTorch, scikit-image, SciPy, pandas, statsmodels and matplotlib

---

## 15. How to cite

If OrganoCa contributed to a publication, thesis, poster or report, please cite it.

> Rafieyan S. (2026). *OrganoCa: automated calcium-imaging analysis of organoids* (version 0.4.1) [Computer software]. https://github.com/saeedrafieyan/OrganoCa
<!-- After the first Zenodo release, add: https://doi.org/10.5281/zenodo.XXXXXXX -->

- Always state the **version** you used (`organoca --version`), and cite the DOI of that version.
- On GitHub, **"Cite this repository"** in the right-hand sidebar gives the citation in APA or BibTeX; it comes from [`CITATION.cff`](CITATION.cff).
- For the Methods section, `params.json` (per recording) and the `settings` sheet (per comparison) record every setting used.
- Please also cite the tools OrganoCa builds on, especially **Cellpose** (Stringer et al., *Nat Methods* 2021; Pachitariu et al., *Nat Methods* 2025) and **napari**.

## 16. Versions

OrganoCa uses [Semantic Versioning](https://semver.org) (MAJOR.MINOR.PATCH):
- **MAJOR:** changes that can alter results or break existing workflows.
- **MINOR:** new features.
- **PATCH:** bug fixes.

Each release is a git tag (`v0.1.0`, …). Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## 17. License

OrganoCa is released under the **Apache License 2.0**; see [`LICENSE`](LICENSE).

You may use, modify and redistribute it, including commercially. If you redistribute OrganoCa or software derived from it, you must:
- keep the copyright notice and the licence;
- keep the [`NOTICE`](NOTICE) file and show its attribution;
- state any changes you made.

The software is provided "as is", without warranty.

Copyright 2026 Saeed Rafieyan ([ORCID 0000-0002-3018-3683](https://orcid.org/0000-0002-3018-3683)), Institute of Physical Chemistry, Polish Academy of Sciences.
