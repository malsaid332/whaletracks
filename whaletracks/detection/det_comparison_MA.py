#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 15:49:05 2026

@author: mariamalsaid
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
sys.path.append('/Users/rhilmo/Documents/GitHub/whaletracks/')

from obspy.clients.fdsn import Client
from obspy import UTCDateTime
import matplotlib.pyplot as plt
import os
import numpy as np
import scipy.signal as sig
import matplotlib.colors as color
import detect_calls as detect
from whaletracks.detection.event_analyzer import EventAnalyzer
from whaletracks.common.util import datetimeToEpoch
import pandas as pd
import whaletracks.common.constants as cn
import time

FINFLAG = True
CHUNK_FILE = "HYS14_HYSB1_1hr_test_chunk.csv"
DET_PATH = "HYS14_HYSB1_1hr_test.csv"

# Turn off blocking per-trace popups so we can build one clean 4-panel figure at the end
PLOTFLAG = False
MP_TS_FLAG = False
MP_SPCT_FLAG = False
PLOTFLAG_STACK = False

CLIENT_CODE = 'EARTHSCOPE'
network = "OO"
station = 'HYS14,HYSB1'
location = '*'
channel = 'HDH,HHZ'

if FINFLAG:
    # HydRid fin whale pulse kernel parameters
    F0 = 25
    F1 = 16
    BDWDTH = 3
    DUR = 1
else:
    # Blue whale B-call characteristics
    F0 = 16
    F1 = 14.3
    BDWDTH = 1
    DUR = 15

STARTTIME = "2025-11-01T00:00:00"
ENDTIME = "2025-11-01T01:00:00"
CHUNK_LENGTH = 3600


def plot_summary_panel(panel_data, utcstart, out_png="HYS14_HYSB1_HDH_HHZ_1hr_panel.png"):
    """Plots a 2-row x 4-column panel of detection scores (top) and spectrograms (bottom)."""
    targets = [
        ("HYS14", "HDH", "OO.HYS14 — Hydrophone (HDH)"),
        ("HYS14", "HHZ", "OO.HYS14 — Seismometer (HHZ)"),
        ("HYSB1", "HDH", "OO.HYSB1 — Hydrophone (HDH)"),
        ("HYSB1", "HHZ", "OO.HYSB1 — Seismometer (HHZ)"),
    ]

    fig, axes = plt.subplots(
        2, 4, figsize=(18, 7.5), dpi=150, sharex="col",
        gridspec_kw={"height_ratios": [1, 1.5]}, constrained_layout=True
    )

    for col, (sta, cha, title) in enumerate(targets):
        ax_score = axes[0, col]
        ax_spec = axes[1, col]
        key = (sta, cha)

        ax_score.set_title(title, fontsize=10.5, fontweight="bold", loc="left")

        if key not in panel_data:
            ax_score.text(0.5, 0.5, f"No data for {sta}.{cha}", ha="center", va="center", transform=ax_score.transAxes)
            ax_spec.text(0.5, 0.5, f"No data for {sta}.{cha}", ha="center", va="center", transform=ax_spec.transAxes)
            continue

        d = panel_data[key]
        times = d["times"]
        values = d["values"]
        f = d["f"]
        t = d["t"]
        Sxx_db = d["Sxx_db"]
        det_df = d["det_df"]
        prom = d["prominence"]

        # --- TOP PANEL: Continuous Detection Score Curve + Picked Peaks ---
        ax_score.plot(times, values, color="steelblue", linewidth=0.8, label="Detection Score")
        ax_score.axhline(prom, color="gray", linestyle=":", linewidth=0.9, label=f"Prominence ({prom})")

        if len(det_df) > 0:
            peak_secs = [UTCDateTime(pt) - utcstart for pt in det_df["peak_time"]]
            ax_score.scatter(
                peak_secs, det_df["peak_signal"],
                color="#ff3333", edgecolor="black", s=35, zorder=5,
                label=f"Detections (n={len(det_df)})"
            )

        ax_score.set_xlim(0, CHUNK_LENGTH)
        ax_score.grid(True, alpha=0.3)
        if col == 0:
            ax_score.set_ylabel("Detection Score")
        ax_score.legend(loc="upper right", fontsize=8, frameon=True)

        # --- BOTTOM PANEL: Spectrogram (15–40 Hz) + Detection Markers ---
        f_mask = (f >= 15) & (f <= 40)
        vmin, vmax = np.percentile(Sxx_db[f_mask], [15, 99])
        pcm = ax_spec.pcolormesh(t, f, Sxx_db, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax_spec.set_ylim(15, 40)
        if col == 0:
            ax_spec.set_ylabel("Frequency (Hz)")
        fig.colorbar(pcm, ax=ax_spec, pad=0.015, label="dB" if col == 3 else "")

        if len(det_df) > 0:
            ax_spec.scatter(
                peak_secs, np.full(len(peak_secs), 38.0),
                marker="v", color="#ff3333", edgecolor="black", s=45, zorder=5
            )

        ax_spec.set_xlabel("Time [seconds]")

    fig.suptitle(
        f"1-Hour Fin Whale Detection Scores & Spectrograms ({utcstart.strftime('%Y-%m-%d %H:%M UTC')})",
        fontsize=13, fontweight="bold"
    )
    plt.savefig(out_png, dpi=200)
    print(f"Saved panel plot to {out_png}")
    plt.show()


def main(STARTTIME, ENDTIME,
         client_code=CLIENT_CODE, f0=F0,
         f1=F1, bdwdth=BDWDTH, dur=DUR,
         detection_pth=DET_PATH,
         chunk_pth=CHUNK_FILE, station_ids=station,
         is_restart=False):

    if os.path.isfile(chunk_pth) and is_restart:
        analyzers = [pd.read_csv(chunk_pth)]
    else:
        analyzers = []

    client = Client(client_code)
    utcstart = UTCDateTime(STARTTIME)
    utcend = UTCDateTime(ENDTIME)

    utcstart_chunk = utcstart
    utcend_chunk = utcstart + CHUNK_LENGTH
    panel_data = {}

    while utcend > utcstart_chunk:
        print(utcstart_chunk)
        retry = 0
        st_raw_exist = False

        while not st_raw_exist and retry < 5:
            try:
                st_raw = client.get_waveforms(
                    network=network, station=station_ids, location=location,
                    channel=channel, starttime=utcstart_chunk,
                    endtime=utcend_chunk, attach_response=False
                )
                st_raw_exist = True
            except Exception as e:
                retry += 1
                print(f"Client failed: Retry {retry} of 5 attempts ({e})")

        if not st_raw_exist:
            print("WARNING: no data available from input station/times")
            utcstart_chunk += CHUNK_LENGTH
            utcend_chunk += CHUNK_LENGTH
            continue

        try:
            st_raw.detrend(type="linear")
        except Exception:
            print("Connection reset error, retrying")
            time.sleep(60 * 5)
            continue

        # Merge any fragmented traces per station/channel cleanly
        st_raw.merge(method=1, fill_value="interpolate")

        analyzers_chunk = []
        for tr in st_raw:
            tr_filt = tr.copy()
            sta_name = tr_filt.stats.station
            cha_name = tr_filt.stats.channel

            if len(tr_filt.data) < tr_filt.stats.sampling_rate * 60 * 2:
                continue
            if tr_filt.data[0] == tr_filt.data[1]:
                continue

            if FINFLAG:
                window_size = 2
                overlap = 0.95
                freqlim = [15, 40]
                snr_limits = [30, 40]
                snr_calllength = 1
                snr_freqwidth = 5
                # Use per-trace channel so HDH gets 1000 and HHZ gets 5000
                prominence = 1000 if cha_name == "HDH" else 5000
                event_dur = 0.3
                distance = 22
                rel_height = 0.8
            else:
                window_size = 5
                overlap = 0.95
                freqlim = [10, 20]
                snr_limits = [14, 16]
                snr_calllength = 4
                snr_freqwidth = 0.6
                prominence = 0.5
                event_dur = 5
                distance = 18
                rel_height = 0.7

            # Make spectrogram
            [f, t, Sxx] = detect.plotwav(
                tr_filt.stats.sampling_rate, tr_filt.data,
                window_size=window_size, overlap=overlap,
                plotflag=False, filt_freqlim=freqlim, ylim=freqlim
            )

            # Make detection kernel
            [tvec, fvec, BlueKernel, freq_inds] = detect.buildkernel(
                f0, f1, bdwdth, dur, f, t, tr_filt.stats.sampling_rate,
                plotflag=False, kernel_lims=detect.finKernelLims
            )

            Sxx_sub = Sxx[freq_inds, :][0]
            f_sub = f[freq_inds]

            # Run cross-correlation detector
            [times, values] = detect.xcorr(
                t, f_sub, Sxx_sub, tvec, fvec, BlueKernel,
                plotflag=False, ylim=freqlim
            )

            # Pick detections
            analyzer_j = EventAnalyzer(
                times, values, utcstart_chunk,
                dur=event_dur, prominence=prominence,
                distance=distance, rel_height=rel_height
            )

            # Store arrays for the 4-panel summary plot (first 1-hour chunk)
            if utcstart_chunk == utcstart:
                Sxx_db = 10 * np.log10(Sxx + 1e-25)
                panel_data[(sta_name, cha_name)] = {
                    "times": times,
                    "values": values,
                    "f": f,
                    "t": t,
                    "Sxx_db": Sxx_db,
                    "det_df": analyzer_j.df.copy(),
                    "prominence": prominence,
                }

            # Calculate SNR info
            [snr, ambient_snr, amps] = detect.get_snr(
                analyzer_j, t, f_sub, Sxx_sub, utcstart_chunk,
                snr_limits=snr_limits, snr_calllength=snr_calllength,
                snr_freqwidth=snr_freqwidth, dur=dur
            )

            if FINFLAG:
                n_det = len(snr)
                peak_freqs = [None] * n_det
                start_freqs = [None] * n_det
                end_freqs = [None] * n_det
                peak_stds = [None] * n_det
                start_stds = [None] * n_det
                end_stds = [None] * n_det
            else:
                [peak_freqs, start_freqs, end_freqs, peak_stds, start_stds, end_stds] = detect.freq_analysis(
                    analyzer_j, t, f_sub, Sxx_sub, utcstart_chunk
                )

            n_rows = analyzer_j.df.shape[0]
            analyzer_j.df[cn.STATION_CODE] = np.repeat(sta_name, n_rows)
            analyzer_j.df["channel_code"] = np.repeat(cha_name, n_rows)
            analyzer_j.df[cn.NETWORK_CODE] = np.repeat(tr_filt.stats.network, n_rows)
            analyzer_j.df[cn.SNR] = snr
            analyzer_j.df["ambient_snr"] = ambient_snr
            analyzer_j.df["peak_frequency"] = peak_freqs
            analyzer_j.df["start_frequency"] = start_freqs
            analyzer_j.df["end_frequency"] = end_freqs
            analyzer_j.df["peak_frequency_std"] = peak_stds
            analyzer_j.df["start_frequency_std"] = start_stds
            analyzer_j.df["end_frequency_std"] = end_stds
            analyzer_j.df["peak_epoch"] = datetimeToEpoch(analyzer_j.df["peak_time"])
            analyzer_j.df["start_epoch"] = datetimeToEpoch(analyzer_j.df["start_time"])
            analyzer_j.df["end_epoch"] = datetimeToEpoch(analyzer_j.df["end_time"])
            analyzers_chunk.append(analyzer_j.df)

        utcstart_chunk += CHUNK_LENGTH
        utcend_chunk += CHUNK_LENGTH
        if analyzers_chunk:
            analyzers.extend(analyzers_chunk)
            new_df = pd.concat(analyzers, ignore_index=True)
            new_df.to_csv(chunk_pth, index=False)

    if len(analyzers) == 0:
        print("WARNING: detections dataframe empty")
        final_analyzer_df = pd.DataFrame()
    else:
        final_analyzer_df = pd.concat(analyzers, ignore_index=True)
        final_analyzer_df.to_csv(detection_pth, index=False)

    # Render and save the 2x4 panel plot
    if panel_data:
        plot_summary_panel(panel_data, utcstart)
    return final_analyzer_df


if __name__ == "__main__":
    main(STARTTIME, ENDTIME)
