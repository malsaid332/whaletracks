#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 16:41:33 2026

@author: mariamalsaid
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fin whale 20-Hz call detector and 4-channel comparison plotter (OO.HYS14 & OO.HYSB1).
Adapted from Rose Hilmo's whaletracks package.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.signal import spectrogram
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from scipy.signal import find_peaks

# Local whaletracks path
WHALETRACKS_DIR = "/Users/mariamalsaid/Documents/whaletracks/"
if WHALETRACKS_DIR not in sys.path:
    sys.path.append(WHALETRACKS_DIR)

import detect_calls as detect
from whaletracks.detection.event_analyzer import EventAnalyzer
from whaletracks.common.util import datetimeToEpoch
import whaletracks.common.constants as cn

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CLIENT_CODE  = "IRIS"
NETWORK      = "OO"
STATIONS     = "HYS14,HYSB1"      # Comma-separated string required by ObsPy
LOCATION     = "*"
CHANNELS     = "HDH,HHZ"          # Hydrophone (HDH) + Vertical Seismometer (HHZ)

STARTTIME    = "2025-11-01T00:00:00"
ENDTIME      = "2025-11-01T01:00:00"
CHUNK_LENGTH = 7200               # Chunk length in seconds

CHUNK_FILE   = "HYS14_HYSB1_1hr_test_raw_chunk.csv"
DET_PATH     = "HYS14_HYSB1_1hr_test_raw.csv"
PLOT_OUT     = "HYS14_HYSB1_1hr_fin_comparison_raw.png"

PLOTFLAG     = False              # False skips per-chunk popups; 4-panel plot runs at end
IS_RESTART   = False              # False forces a clean run on the 1-hour test window

# Hydrate Ridge fin whale kernel parameters
F0, F1, BDWDTH, DUR = 30.0, 20.0, 3.0, 1.0


# =============================================================================
# 2. DETECTION PIPELINE
# =============================================================================
def run_detection(
    starttime=STARTTIME,
    endtime=ENDTIME,
    client_code=CLIENT_CODE,
    f0=F0,
    f1=F1,
    bdwdth=BDWDTH,
    dur=DUR,
    detection_pth=DET_PATH,
    chunk_pth=CHUNK_FILE,
    station_ids=STATIONS,
    is_restart=IS_RESTART,
):
    if os.path.isfile(chunk_pth) and is_restart:
        analyzers = [pd.read_csv(chunk_pth)]
    else:
        analyzers = []

    client = Client(client_code)
    utcstart = UTCDateTime(starttime)
    utcend = UTCDateTime(endtime)

    utcstart_chunk = utcstart
    utcend_chunk = min(utcend, utcstart + CHUNK_LENGTH)

    while utcend > utcstart_chunk:
        print(f"Processing chunk: {utcstart_chunk} -> {utcend_chunk}")

        st_raw = None
        for attempt in range(1, 6):
            try:
                st_raw = client.get_waveforms(
                    network=NETWORK,
                    station=station_ids,
                    location=LOCATION,
                    channel=CHANNELS,
                    starttime=utcstart_chunk,
                    endtime=utcend_chunk,
                    attach_response=False,
                )
                break
            except FDSNNoDataException:
                print(f"  No data archived for {utcstart_chunk} -> {utcend_chunk}")
                break
            except Exception as err:
                print(f"  Attempt {attempt}/5 failed: {err}")
                time.sleep(2)

        if st_raw is None or len(st_raw) == 0:
            utcstart_chunk += CHUNK_LENGTH
            utcend_chunk = min(utcend, utcstart_chunk + CHUNK_LENGTH)
            continue

        # Validate & detrend traces safely (prevents SciPy NaN/matmul warnings)
        valid_traces = []
        for tr in st_raw:
            tr.data = tr.data.astype(np.float64)
            if len(tr.data) < tr.stats.sampling_rate * 120:
                continue
            if not np.isfinite(tr.data).all() or np.ptp(tr.data) == 0:
                print(f"  Skipping bad/flat trace: {tr.id}")
                continue
            tr.detrend(type="linear")
            valid_traces.append(tr)

        analyzers_chunk = []
        stats_list = []
        
        for tr in valid_traces:
            tr_filt = tr.copy()
            cha = tr_filt.stats.channel

            # Spectrogram & event metrics (scaled by channel raw counts)
            window_size = 2
            overlap = 0.95
            freqlim = [15, 40]
            prominence = 800 if cha == "HDH" else 500 # equalized because median signal amplitude of HDH data is ~10x greater than HHZ
            event_dur = 0.3
            distance = 22
            rel_height = 0.8

            # 1. Build spectrogram
            f, t, Sxx = detect.plotwav(
                tr_filt.stats.sampling_rate,
                tr_filt.data,
                window_size=window_size,
                overlap=overlap,
                plotflag=False,
                filt_freqlim=freqlim,
                ylim=freqlim,
            )

            # 2. Build fin whale downsweep kernel
            tvec, fvec, BlueKernel, freq_inds = detect.buildkernel(
                f0, f1, bdwdth, dur, f, t,
                tr_filt.stats.sampling_rate,
                plotflag=False,
                kernel_lims=detect.finKernelLims,
            )

            # Subset spectrogram to kernel frequency range
            Sxx_sub = Sxx[freq_inds, :][0]
            f_sub = f[freq_inds]

            # 3. Cross-correlate kernel with spectrogram
            times, values = detect.xcorr(
                t, f_sub, Sxx_sub, tvec, fvec, BlueKernel,
                plotflag=PLOTFLAG,
                ylim=freqlim,
            )

            # # Normalize cross-correlation score to standard deviations (sigma) above background
            # med = np.median(values)
            # mad = np.median(np.abs(values - med)) * 1.4826 + 1e-12
            # values_norm = (values - med) / mad

            # Uniform threshold across ALL stations & channels (e.g., 5.0 sigma)
            #prominence = 5.0
            
            _, props = find_peaks(values, prominence=0, distance=distance)
            proms = props["prominences"]
            stats_list.append({
                "id": tr_filt.id,
                "median": np.median(values),
                "p90": np.percentile(values, 90),
                "p99": np.percentile(values, 99),
                "max": np.max(values),
                "prom_p95": np.percentile(proms, 95) if len(proms) else np.nan,
                "prom_p99": np.percentile(proms, 99) if len(proms) else np.nan,
                "n_above_thresh": int(np.sum(proms >= prominence)),
            })
            # 4. Pick peaks using EventAnalyzer on normalized score
            analyzer_j = EventAnalyzer(
               times,
               values,
               utcstart_chunk,
               dur=event_dur,
               prominence=prominence,
               distance=distance,
               rel_height=rel_height,
           )

            if len(analyzer_j.df) > 0:
                # Tag station & channel so multi-station/channel detections stay separated
                analyzer_j.df["network"] = tr_filt.stats.network
                analyzer_j.df["station"] = tr_filt.stats.station
                analyzer_j.df["channel"] = tr_filt.stats.channel
                analyzers_chunk.append(analyzer_j.df)
        
        if stats_list:
            print("\n--- Raw Cross-Correlation & Prominence Summary ---")
            print(pd.DataFrame(stats_list).to_string(index=False, float_format="%.1f"))
            print("--------------------------------------------------\n")
            
        if analyzers_chunk:
            analyzers.extend(analyzers_chunk)
            pd.concat(analyzers, ignore_index=True).to_csv(chunk_pth, index=False)

        utcstart_chunk += CHUNK_LENGTH
        utcend_chunk = min(utcend, utcstart_chunk + CHUNK_LENGTH)

    if not analyzers:
        print("WARNING: Detections dataframe empty.")
        return None

    df_final = pd.concat(analyzers, ignore_index=True)
    df_final.to_csv(detection_pth, index=False)
    print(f"Saved {len(df_final)} detections to {detection_pth}")
    return df_final

# =============================================================================
# 3. 4-PANEL SPECTROGRAM & DETECTION COMPARISON PLOT
# =============================================================================
def plot_comparison(df):
    if df is None or len(df) == 0:
        print("Skipping plot: no detections available to overlay.")
        return

    # Convert UTCDateTime, epoch float, or ISO string to UTC datetime
    time_col = "start_time" if "start_time" in df.columns else [c for c in df.columns if "time" in c.lower()]
    df["datetime"] = pd.to_datetime(
        [t.datetime if isinstance(t, UTCDateTime) else t for t in df[time_col]],
        utc=True,
    )

    t_start = UTCDateTime(STARTTIME)
    t_end = UTCDateTime(ENDTIME)

    client = Client(CLIENT_CODE)
    st = client.get_waveforms(NETWORK, STATIONS, LOCATION, CHANNELS, t_start, t_end, attach_response=False)

    targets = [
        ("HYS14", "HDH", "OO.HYS14 — Hydrophone (HDH)"),
        ("HYS14", "HHZ", "OO.HYS14 — Seismometer (HHZ)"),
        ("HYSB1", "HDH", "OO.HYSB1 — Hydrophone (HDH)"),
        ("HYSB1", "HHZ", "OO.HYSB1 — Seismometer (HHZ)"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), dpi=150, sharex=True, constrained_layout=True)

    for ax, (sta, cha, title) in zip(axes, targets):
        sub_st = st.select(station=sta, channel=cha)
        if len(sub_st) == 0:
            ax.text(0.5, 0.5, f"No waveform data for {sta}.{cha}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontweight="bold", loc="left")
            continue

        tr = sub_st[0].copy()
        tr.data = tr.data.astype(np.float64)
        tr.detrend("demean")
        tr.filter("bandpass", freqmin=12.0, freqmax=45.0, corners=4, zerophase=True)

        fs = tr.stats.sampling_rate
        nperseg = int(fs * 2.0)
        noverlap = int(nperseg * 0.90)
        f, t, Sxx = spectrogram(tr.data, fs=fs, nperseg=nperseg, noverlap=noverlap)
        Sxx_db = 10 * np.log10(Sxx + 1e-25)

        t_times = [pd.Timestamp((tr.stats.starttime + sec).datetime, tz="UTC") for sec in t]
        band_mask = (f >= 15) & (f <= 40)
        vmin, vmax = np.percentile(Sxx_db[band_mask], [5, 99])

        pcm = ax.pcolormesh(t_times, f, Sxx_db, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_ylim(15, 40)
        ax.set_ylabel("Freq (Hz)")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        fig.colorbar(pcm, ax=ax, pad=0.01, label="dB")

        det_sub = df[(df["station"] == sta) & (df["channel"] == cha)]
        if len(det_sub) > 0:
            ax.scatter(
                det_sub["datetime"],
                np.full(len(det_sub), 37.5),
                marker="v",
                color="#ff3333",
                edgecolor="black",
                s=65,
                zorder=5,
                label=f"Detections (n={len(det_sub)})",
            )
            ax.legend(loc="upper right", frameon=True)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axes[-1].set_xlabel(f"Time UTC ({t_start.date})")
    fig.suptitle(
        "1-Hour Fin Whale Spectrogram & Detections: HYS14 vs. HYSB1 (HDH vs. HHZ)",
        fontsize=13,
        fontweight="bold",
    )

    out_path = os.path.abspath(PLOT_OUT)
    plt.savefig(out_path, dpi=200)
    print(f"Saved comparison figure to: {out_path}")
    plt.show()


if __name__ == "__main__":
    # Uses your already-saved CSV so the plot generates in ~3 seconds:
    detections_df = run_detection()
    plot_comparison(detections_df)



# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CLIENT_CODE = "EARTHSCOPE"
NETWORK     = "OO"
STATION     = "HYSB1"
LOCATION    = "*"
CHANNELS    = "HDH,HHZ"

STARTTIME   = "2025-11-01T00:00:00"
DURATION    = 300                   # 5 minutes (in seconds)
OUT_PNG     = "HYSB1_5min_waveform_spectrogram.png"

# =============================================================================
# 2. FETCH & FILTER DATA
# =============================================================================
t_start = UTCDateTime(STARTTIME)
t_end   = t_start + DURATION

client = Client(CLIENT_CODE)
st = client.get_waveforms(NETWORK, STATION, LOCATION, CHANNELS, t_start, t_end, attach_response=False)

targets = [
    ("HDH", "Hydrophone (HDH)", "#1b9e77"),
    ("HHZ", "Vertical Seismometer (HHZ)", "#7570b3"),
]

# =============================================================================
# 3. PLOT WAVEFORMS (TOP) & SPECTROGRAMS (BOTTOM)
# =============================================================================
# Load detections and convert to elapsed seconds from t_start
CSV_PATH = "HYS14_HYSB1_1hr_test_raw.csv"   # Change to your CSV filename if needed
df_det = pd.read_csv(CSV_PATH)
det_utc = pd.to_datetime(df_det["start_time"], utc=True)
t0_pd   = pd.Timestamp(t_start.datetime, tz="UTC")
df_det["sec_from_start"] = (det_utc - t0_pd).dt.total_seconds()

# Filter to current station and 5-minute window
df_win = df_det[
    (df_det["station"] == STATION)
    & (df_det["sec_from_start"] >= 0)
    & (df_det["sec_from_start"] <= DURATION)
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 8),
    dpi=150,
    sharex="col",
    sharey="row",              # Locks the y-axes across the waveform row (and spectrogram row)
    constrained_layout=True,
)

for col, (cha, label, color) in enumerate(targets):
    ax_wav  = axes[0, col]
    ax_spec = axes[1, col]

    sub_st = st.select(channel=cha)
    if len(sub_st) == 0:
        ax_wav.text(0.5, 0.5, f"No data for {STATION}.{cha}", ha="center", va="center", transform=ax_wav.transAxes)
        ax_wav.set_title(f"OO.{STATION} — {label}", fontweight="bold")
        continue

    tr = sub_st[0].copy()
    tr.data = tr.data.astype(np.float64)
    tr.detrend("demean")
    tr.filter("bandpass", freqmin=12.0, freqmax=45.0, corners=4, zerophase=True)

    # Time axis in seconds from start
    fs = tr.stats.sampling_rate
    t_wav = np.arange(len(tr.data)) / fs

    # Detection picks (in seconds) for this channel
    picks = df_win[df_win["channel"] == cha]["sec_from_start"].values

    # --- Top Panel: Filtered Waveform + Detection Lines ---
    ax_wav.plot(t_wav, tr.data, color=color, linewidth=0.6)
    for idx_p, t_pick in enumerate(picks):
        ax_wav.axvline(
            t_pick,
            color="#e41a1c",
            linestyle="--",
            linewidth=1.0,
            alpha=0.85,
            label=f"Detections (n={len(picks)})" if idx_p == 0 else None,
        )
    if len(picks) > 0:
        ax_wav.legend(loc="upper right", frameon=True)

    ax_wav.set_title(f"OO.{STATION} — {label}", fontsize=12, fontweight="bold")
    ax_wav.set_ylabel("Filtered Counts (12–45 Hz)" if col == 0 else "")
    ax_wav.set_ylim(-2000, 2000) # Identical symmetric y-axis limit for both channels
    ax_wav.grid(True, linestyle=":", alpha=0.5)

    # --- Bottom Panel: High-Resolution Spectrogram + Detection Markers ---
    win_sec  = 2                  # 0.25 (sharp time), 0.5 (balanced), 2.0 (sharp freq)
    nperseg  = 400
    noverlap = int(nperseg * 0.90)  # 90% overlap
    nfft     = 4096               # Zero-pads for smooth frequency rendering

    f, t_spec, Sxx = spectrogram(
        tr.data,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    Sxx_db = 10 * np.log10(Sxx + 1e-25)

    band_mask = (f >= 15) & (f <= 40)
    vmin, vmax = np.percentile(Sxx_db[band_mask], [5, 99.5])

    pcm = ax_spec.pcolormesh(t_spec, f, Sxx_db, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)

    if len(picks) > 0:
        ax_spec.scatter(
            picks,
            np.full(len(picks), 37.5),
            marker="v",
            color="#ff3333",
            edgecolor="black",
            s=75,
            zorder=5,
            label=f"Picks (n={len(picks)})",
        )
        ax_spec.legend(loc="upper right", frameon=True)

    ax_spec.set_ylim(15, 40)
    ax_spec.set_xlim(0, DURATION)
    ax_spec.set_xlabel(f"Seconds since {t_start.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    ax_spec.set_ylabel("Frequency (Hz)" if col == 0 else "")
    fig.colorbar(pcm, ax=ax_spec, pad=0.015, label="Power (dB)")

fig.suptitle(f"5-Minute Fin Whale Band Waveform & Spectrogram — OO.{STATION}", fontsize=14, fontweight="bold")

out_path = os.path.abspath(OUT_PNG)
plt.savefig(out_path, dpi=200)
print(f"Saved figure to: {out_path}")
plt.show()
