# whaletracks: repository overview

*Written by reading through the code and files in this folder, December 2026.*

## What it is

**whaletracks** is a Python research toolkit for finding **whale calls in ocean-bottom seismometer (OBS) and hydrophone recordings**. It began at UW eScience; `setup.py` lists the authors as R. Hilmo and J. Hellerstein, and the license is MIT. The code:

1. **Downloads** waveform data from the IRIS / EarthScope FDSN data service with ObsPy.
2. **Detects** fin whale 20 Hz pulses, blue whale A/B calls, and Bryde's whale calls by **spectrogram cross-correlation** against a synthetic call "kernel".
3. **Measures** each detection: time, peak score, SNR, and, for blue calls, start/peak/end frequency. Results go to CSV.
4. **Finds multipath arrivals** (echoes off the sea surface and seafloor) for each call, and turns their timing into a **range estimate** (how far the whale is from the instrument).
5. **Verifies, compares and plots** detections: manual pickers, ROC / false-alarm analysis, hourly and daily histograms, and hydrophone-vs-seismometer comparisons.

The code is mostly a set of **scripts you configure by editing the constants at the top of the file** and then run (e.g. `ipython` → `run main_detection.py`). It is not a library with a command-line interface.

---

## How detection works

The core pipeline is in `whaletracks/detection/main_detection.py`, with helpers in `detect_calls.py` and `event_analyzer.py`. Every other detection script is a variant of it.

```
IRIS/EarthScope ──get_waveforms──► raw trace (one chunk, e.g. 1 hour)
        │  detrend, skip short/flat (bad) traces
        ▼
detect.plotwav()      band-pass filter + spectrogram (fin: 15–40 Hz, 2 s windows, 95% overlap;
                      blue: 10–20 Hz, 5 s windows)
        ▼
detect.buildkernel()  synthetic call template: a "Mexican-hat" ridge sweeping linearly from
                      F0 → F1 Hz over DUR seconds with width BDWDTH
        ▼
detect.xcorr()        slide kernel along spectrogram → detection-score time series
        ▼
EventAnalyzer         scipy.signal.find_peaks on the score (prominence, min width,
                      min spacing) → one row per call: start/peak/end time, peak_signal
        ▼
detect.get_snr()      SNR vs. surrounding noise, ambient SNR
detect.freq_analysis()  (blue calls only) start/peak/end frequency and spread
        ▼
CHUNK_FILE (appended after every chunk so a long run can restart) → DET_PATH (final CSV)
```

**Kernel presets.** `main_detection.py` contains commented-out `F0/F1/BDWDTH/DUR` sets tuned per region and call type: fin low/high pulse, Bryde's, Marianas, ENAM, Hawaii, Puerto Rico, Hydrate Ridge, and blue A/B calls. The active set is **Hydrate Ridge fin: 25 → 16 Hz, 3 Hz bandwidth, 1 s**.

**Multipath options** (`MP_TS_FLAG`, `MP_SPCT_FLAG`). After detection the code can:
- stack the spectrogram or the Hilbert amplitude envelope around each call (`stack_spect`, `stack_times`),
- autocorrelate the detection score,
- and pick up to 5 echo arrivals per call with `EventAnalyzer.mp_picker`. These go in the columns `arrival_1..5`, `amp_1..5` and `err_1..5`.

### Output CSV columns

These are defined in `whaletracks/common/constants.py` as `SCM_DETECTION`:

`duration, start_time, peak_time, end_time, *_epoch, peak_signal (detection score), min_signal, snr, ambient_snr, peak/start/end_frequency (+ _std), threshold, network, station[, channel]`

The frequency columns are left empty for fin whales.

---

## Ranging (how far away is the whale?)

- `basic_ranging_model.py` holds the geometry for the arrivals. `basic_ranging(depth, ss, sed_speed, t)` predicts the arrival-time differences between the direct path, surface-reflected multiples, and sediment/basement reflections, as a function of horizontal distance (0–20 km), for a given water depth, sound speed, sediment speed and sediment thickness.
- `plot_ranges_calltimings*.py` match the measured multipath timings to that model, or to **BELLHOP** ray-trace tables such as `Marianas_bellhop_arrivals_40km.csv`, and write the ranges to CSV. Site presets (depth and sound speed) cover Alaska LD41/WD59/WD62, Hawaii, ENAM X06/X08, Marianas, MOMAR, **Hydrate Ridge (817 m)** and Portugal.
- `MultipathRanging_CORTADO.py`, `MP_Marianas_automation*.py`, `MP_Brydes_Marianas_B19_test.py` and `MP_rewrite_11_12_GulfCadiz12_mseed.py` are automated detection-plus-multipath runs for particular deployments (Marianas station B19 network XF, Bryde's whales, Gulf of Cadiz, Puerto Rico). Station tables for them: `Marianas_sites_example.csv`, `Station_info_Marianas_Brydes.csv`.

---

## Verification and manual picking

| Script | Purpose |
|---|---|
| `BlueCall_manual_picker.py` + `detect_manual.py` | Shows 15-min spectrograms so you can click blue whale A/B calls; saves the picks with SNR and frequency |
| `fin_call_verification.py` | Plots spectrograms with the automatic fin detections overlaid, so you can mark them true or false |
| `detection_xuyang/` | Xuyang's 2021 study at OOI **Axial Base (AXBA1)** and **Hydrate Ridge Slope Base (HYSB1)**: manual vs. automatic comparison (`time_compare`, `detection_compare`, `manual_revise`), false and missed rates per kernel (`kernel_eval`), threshold choice and ROC (`finding_cutoff`, `*_ROC.csv`), low vs. high-frequency fin calls and frequency slopes (`l-h_AXBA1`, `slope_analyze`, `freq_create_lib`), detection counts and histograms, and a station topography map (`station_loc`) |

---

## Current work: Hydrate Ridge, Nov 2025 – Jan 2026

The newest scripts, ending in `_MA.py` or dated Nov–Dec 2026, apply the fin detector to the **OOI Regional Cabled Array** at Hydrate Ridge, network `OO`:

- **Stations:** `HYS14` (Hydrate Ridge summit) and `HYSB1` (Slope Base)
- **Channels:** `HDH` (hydrophone) and `HHZ` (vertical seismometer)
- **Time window:** 2025-11-01 → 2026-02-01

| Script | What it does |
|---|---|
| `main_detection_12162026.py` | Clean fin-detector run on HYSB1 HHZ for Nov 2025 → `csv/fin_nov2025_HHZ_HYSB1.csv` |
| `maindet_MA.py` | Detector over both stations and both channels, plus a 4-panel comparison plot |
| `det_comparison_MA.py` | Another version of the 4-channel, 1-hour comparison panel |
| `1day_histogram_MA.py` | 1-day run with hourly detection histograms per station/channel → `figures/HYS14_HYSB1_1day_histogram.png` |
| `3month_histogram_MA.py` | 3-month run with daily histograms → `figures/HYS14_HYSB1_3mo_histogram.png` |
| `1month_test_12182026.py` | 3-panel 1-month summary from a results CSV: daily counts, SNR over time, hour-of-day pattern |
| `plot_detections_MA.py` | Quick histogram of detections with `peak_signal > 1000` |

Results are in `csv/` (1-hour tests, 1-day, 3-month, and `*_chunk.csv` restart files) and in `figures/` (histograms, fin-call comparison panels, a 5-minute waveform plus spectrogram).

---

## Repository map

```
whaletracks/
├── README.md, notes.md, LICENSE, setup.py, environment.yml
├── setup.sh / setup_env.sh / setup_data.sh / setup_run.sh   conda env, git-lfs, PYTHONPATH
├── common_python/database/database_util.py   CSV → SQLite helpers
├── whaletracks/
│   ├── common/constants.py   paths, column names, table schemas
│   ├── common/util.py        date ↔ epoch conversion, complex-number strings
│   ├── build_data/
│   │   ├── db_builder.py     DBBuilder: pulls station/channel metadata (incl. instrument
│   │   │                     response poles/zeros) from IRIS into data/whaletracks.db
│   │   └── db_accessor.py    DBAccessor: reads those tables back as DataFrames
│   └── detection/            all detection, multipath, ranging and plotting scripts (above)
│       └── detection_xuyang/ 2021 verification / ROC study
├── examples/                 notebooks (DB construction, GeoPandas/IRIS station mapping),
│                             read_detections.py, USA shapefiles, Data.zip
├── csv/                      detection outputs (Hydrate Ridge 2025–26)
└── figures/                  output plots
```

Files ending in `_old.py`, and the `*_Xuyang.py` copies, are older versions kept for reference.

---

## Setup and running

```bash
conda env create -f environment.yml     # numpy, pandas, scipy, matplotlib, obspy, notebook, hi
conda activate whaletracks
python setup.py develop
source setup_run.sh                     # adds repo + common_python to PYTHONPATH
cd whaletracks/detection
ipython
run main_detection_12162026.py          # after editing the constants at the top
```

`notes.md` says there are two conda environments: `whaletracks`, without ObsPy, and `whale`, with ObsPy. The detectors need ObsPy.

---

## Things to know: caveats found while reading

- **Hard-coded paths.** Most scripts `sys.path.append(...)` to another person's machine (`/Users/rhilmo/...`, `/Users/wader/...`, `/Users/xuyang/...`), and some write output to absolute paths under `/Users/mariamalsaid/Documents/whaletracks/csv/`. Running `setup_run.sh` makes most of the `sys.path` lines unnecessary.
- **Fixed in Dec 2026:** `main_detection.py` and `det_comparison_MA.py` used to fail before running. Both now run end to end on a 10-minute test window. The fixes:
  - `main_detection.py`:
    - fixed the indentation in the plotting block, which now plots the current trace instead of an undefined `st`
    - removed a leftover debugger stop (`pdb.set_trace()`)
    - replaced `DataFrame.append` with `pd.concat`
    - fixed the unpacking of `stack_times`, which returns 3 values
    - gave the per-call multipath picks their own table, since mixing them with the spectrogram picks added empty rows
    - **New output columns:** the stacked-envelope picks are now saved as `stack_arrival_*`, `stack_amp_*` and `stack_err_*`. The per-call picks keep the names `arrival_*`, `amp_*` and `err_*`.
  - `det_comparison_MA.py`:
    - fixed the indentation at the end of `main()` and the `if __name__ == "__main__"` line
    - added the missing percentiles (`[15, 99]`) for the spectrogram colour scale
- **Schema bug.** In `constants.py`, `SCM_MULTIPATHS` is defined, but the line after it appends `SCM_CHANNEL` a second time. So "multipaths" never makes it into `SCHEMA` / `TABLES`.
- **Pinned NumPy.** `setup.py` pins `numpy~=1.16` and also lists `homebrew` and `git-lfs` as pip requirements. Those two aren't pip packages, so installing from `environment.yml` is the safer route. Other scripts, such as the `MP_*` multipath runs and `BlueCall_manual_picker.py`, may still use `DataFrame.append`, which was removed in pandas 2.x.
- **Data directory.** `constants.py` and `setup_data.sh` expect a `data/` folder (station CSV, `whaletracks.db`), and that folder is not present here. Sample data is in `examples/Data.zip`.
- **Not a git repo.** This copy is not under git. A separate copy at `~/Documents/GitHub/whaletracks` is.
