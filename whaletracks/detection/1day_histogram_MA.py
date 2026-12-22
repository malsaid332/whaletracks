#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 00:07:40 2026

@author: mariamalsaid
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1-day fin whale detection and hourly histogram comparison
for OO.HYS14 and OO.HYSB1 (HDH hydrophone vs. HHZ seismometer).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

# Local whaletracks paths
WHALETRACKS_DIR = "/Users/mariamalsaid/Documents/whaletracks"
sys.path.extend([WHALETRACKS_DIR, os.path.join(WHALETRACKS_DIR, "whaletracks", "detection")])

import detect_calls as detect
from whaletracks.detection.event_analyzer import EventAnalyzer

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CLIENT_CODE  = "EARTHSCOPE"
NETWORK      = "OO"
STATIONS     = "HYS14,HYSB1"
LOCATION     = "*"
CHANNELS     = "HDH,HHZ"

STARTTIME    = "2025-11-01T00:00:00"
ENDTIME      = "2025-11-02T00:00:00"
CHUNK_FILE   = "HYS14_HYSB1_1day_chunk.csv"
DET_PATH     = "HYS14_HYSB1_1day.csv"
OUT_PNG      = "HYS14_HYSB1_1day_histogram.png"

CHUNK_LENGTH = 7200               # 2-hour chunks (12 chunks total for 1 day)
PLOTFLAG     = False
IS_RESTART   = True

# Hydrate Ridge fin whale kernel parameters
F0, F1, BDWDTH, DUR = 30.0, 20.0, 3.0, 1.0


# =============================================================================
# 2. 1-DAY DETECTION PIPELINE
# =============================================================================
def run_detection():
    if os.path.isfile(CHUNK_FILE) and IS_RESTART:
        analyzers = [pd.read_csv(CHUNK_FILE)]
    else:
        analyzers = []

    client = Client(CLIENT_CODE)
    utcstart = UTCDateTime(STARTTIME)
    utcend = UTCDateTime(ENDTIME)

    utcstart_chunk = utcstart
    utcend_chunk = min(utcend, utcstart + CHUNK_LENGTH)

    while utcend > utcstart_chunk:
        print(f"Processing chunk: {utcstart_chunk} -> {utcend_chunk}")

        st_raw = None
        for attempt in range(1, 6):
            try:
                st_raw = client.get_waveforms(
                    network=NETWORK,
                    station=STATIONS,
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

        valid_traces = []
        for tr in st_raw:
            tr.data = tr.data.astype(np.float64)
            if len(tr.data) < tr.stats.sampling_rate * 120:
                continue
            if not np.isfinite(tr.data).all() or np.ptp(tr.data) == 0:
                print(f"  Skipping bad/flat trace: {tr.id}")
                continue
            tr.detrend(type="demean")
            valid_traces.append(tr)

        analyzers_chunk = []

        for tr in valid_traces:
            tr_filt = tr.copy()

            window_size = 2
            overlap = 0.95
            freqlim = [15, 40]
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

            # 2. Build fin whale kernel
            tvec, fvec, BlueKernel, freq_inds = detect.buildkernel(
                F0, F1, BDWDTH, DUR, f, t,
                tr_filt.stats.sampling_rate,
                plotflag=False,
                kernel_lims=detect.finKernelLims,
            )

            Sxx_sub = Sxx[freq_inds, :][0]
            f_sub = f[freq_inds]

            # 3. Cross-correlate kernel with spectrogram
            times, values = detect.xcorr(
                t, f_sub, Sxx_sub, tvec, fvec, BlueKernel,
                plotflag=PLOTFLAG,
                ylim=freqlim,
            )

            # Normalize score to standard deviations (sigma) above background
            med = np.median(values)
            mad = np.median(np.abs(values - med)) * 1.4826 + 1e-12
            values_norm = (values - med) / mad

            # 4. Pick peaks (5.0 sigma threshold across all channels)
            analyzer_j = EventAnalyzer(
                times, values_norm, utcstart_chunk,
                dur=event_dur,
                prominence=5.0,
                distance=distance,
                rel_height=rel_height,
            )

            if len(analyzer_j.df) > 0:
                analyzer_j.df["network"] = tr_filt.stats.network
                analyzer_j.df["station"] = tr_filt.stats.station
                analyzer_j.df["channel"] = tr_filt.stats.channel
                analyzers_chunk.append(analyzer_j.df)

        if analyzers_chunk:
            analyzers.extend(analyzers_chunk)
            pd.concat(analyzers, ignore_index=True).to_csv(CHUNK_FILE, index=False)

        utcstart_chunk += CHUNK_LENGTH
        utcend_chunk = min(utcend, utcstart_chunk + CHUNK_LENGTH)

    if not analyzers:
        print("WARNING: Detections dataframe empty.")
        return None

    df_final = pd.concat(analyzers, ignore_index=True)
    df_final.to_csv(DET_PATH, index=False)
    print(f"Saved {len(df_final)} detections to {DET_PATH}")
    return df_final


# =============================================================================
# 3. 1-DAY HOURLY HISTOGRAM PLOT
# =============================================================================
def plot_1day_histogram(df):
    if df is None or len(df) == 0:
        print("Skipping histogram: no detections available.")
        return

    df["datetime"] = pd.to_datetime(
        [t.datetime if isinstance(t, UTCDateTime) else t for t in df["start_time"]],
        utc=True,
    )

    t_min = pd.Timestamp(STARTTIME, tz="UTC")
    t_max = pd.Timestamp(ENDTIME, tz="UTC")
    df_day = df[(df["datetime"] >= t_min) & (df["datetime"] < t_max)].copy()
    bins = pd.date_range(start=t_min, end=t_max, freq="1h")

    stations = [
        ("HYS14", "OO.HYS14 — Hydrate Summit 1-4 (777 m)"),
        ("HYSB1", "OO.HYSB1 — Hydrate Slope Base (2,907 m)"),
    ]
    channels = [
        ("HDH", "Hydrophone (HDH)", "#1b9e77"),
        ("HHZ", "Seismometer (HHZ)", "#7570b3"),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 8),
        dpi=150,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for row, (sta, sta_title) in enumerate(stations):
        for col, (cha, cha_label, color) in enumerate(channels):
            ax = axes[row, col]
            sub = df_day[(df_day["station"] == sta) & (df_day["channel"] == cha)]

            ax.hist(
                sub["datetime"],
                bins=bins,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.9,
                label=f"{cha_label} (Total: {len(sub):,})",
            )

            ax.set_title(f"{sta_title} | {cha_label}", fontsize=11, fontweight="bold", loc="left")
            if col == 0:
                ax.set_ylabel("Detections / Hour")
            ax.legend(loc="upper right", frameon=True)
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    axes[-1, 0].xaxis.set_major_locator(mdates.HourLocator(interval=2))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1, 0].set_xlim(t_min, t_max)
    axes[-1, 0].set_xlabel("Time UTC (2025-11-01)")
    axes[-1, 1].set_xlabel("Time UTC (2025-11-01)")

    fig.suptitle(
        "1-Day Hourly Fin Whale Detections: OO.HYS14 vs. OO.HYSB1 (2025-11-01)",
        fontsize=14,
        fontweight="bold",
    )

    out_path = os.path.abspath(OUT_PNG)
    plt.savefig(out_path, dpi=200)
    print(f"Saved 1-day histogram to: {out_path}")
    plt.show()


if __name__ == "__main__":
    df_detections = run_detection()
    plot_1day_histogram(df_detections)
