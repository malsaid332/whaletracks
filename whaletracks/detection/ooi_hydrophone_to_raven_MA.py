#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OOI Slope Base (HYSB1) broadband hydrophone -> file list + WAV files for Raven Pro.

1. Lists every 5-minute miniSEED file on the OOI raw data server for LIST_START..LIST_END
   and saves the list (url, filename, start/end time) to OUT_CSV, plus a daily-coverage figure.
2. Downloads the files for DL_START..DL_END to DATA_ROOT, writes each one's original
   sample values, unchanged, into a 32-bit WAV at the native 64 kHz sample rate, and writes one Raven "file list" per day
   (File > Open Sound Files > select the .txt) so a day opens as one continuous recording.

Instrument: RS01SLBS / LJ01A / HYDBBA102 (files are labelled OO.HYVM1..YDH).
Each day's folder may have an "addendum/" subfolder holding late-arriving files; both are listed.
Safe to stop and rerun: finished files are skipped.

@author: mariamalsaid
"""

import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from obspy import UTCDateTime, read
from scipy.io import wavfile

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_URL = "https://rawdata.oceanobservatories.org/files/RS01SLBS/LJ01A/HYDBBA102"

LIST_START = "2025-11-01"   # date range for the file-path list (end date not included)
LIST_END = "2026-02-01"

DL_START = "2025-11-01"     # date range to download + convert (end date not included)
DL_END = "2025-11-02"       # 1-day test; set to "2025-12-01" for all of November

# Mac internal disk, outside the git repo. ("Mariam's Research" is NTFS = read-only on macOS.)
DATA_ROOT = os.path.expanduser("~/Documents/whaletracks_data/HYSB1_HYDBBA102")
WAV_BITS = 32               # exact original sample values (int32), no rescaling
KEEP_MSEED = False          # delete each miniSEED once its WAV is written

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_CSV = os.path.join(REPO_DIR, "csv", "HYSB1_HYDBB_filepaths_2025-11_2026-01.csv")
FIG_PATH = os.path.join(REPO_DIR, "figures", "HYSB1_HYDBB_daily_coverage")

FILE_SECONDS = 300          # each OOI file holds 5 minutes
FILES_PER_DAY = 86400 // FILE_SECONDS
APPROX_MSEED_BYTES = 34.4e6
STATION_LABEL = "HYSB1"

FILE_RE = re.compile(r'href="\./?(OO-[^"]+?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)\.mseed)"')

# Publication-quality figure defaults (CLAUDE.md)
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})


# =============================================================================
# 1. LIST FILES
# =============================================================================
def _days(start, end):
    d = datetime.strptime(start, "%Y-%m-%d")
    stop = datetime.strptime(end, "%Y-%m-%d")
    while d < stop:
        yield d
        d += timedelta(days=1)


def _get(session, url, retries=3, **kw):
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, timeout=60, **kw)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries - 1} for {url} ({e})")
            time.sleep(5 * attempt)


def list_day(session, date):
    """Return a list of (url, filename, start UTCDateTime) for one day."""
    day_url = f"{BASE_URL}/{date:%Y/%m/%d}/"
    r = _get(session, day_url)
    if r.status_code == 404:
        return []
    rows = [(day_url + fname, fname, UTCDateTime(tstr))
            for fname, tstr in sorted(set(FILE_RE.findall(r.text)))]
    # Files that arrived late are kept in an "addendum/" subfolder of the day
    if 'href="addendum/"' in r.text:
        add_url = day_url + "addendum/"
        ra = _get(session, add_url)
        if ra.status_code != 404:
            have = {fname for _, fname, _ in rows}
            rows += [(add_url + fname, fname, UTCDateTime(tstr))
                     for fname, tstr in sorted(set(FILE_RE.findall(ra.text)))
                     if fname not in have]
    return rows


def get_filepaths(session, start, end):
    rows = []
    for d in _days(start, end):
        day_rows = list_day(session, d)
        print(f"{d:%Y-%m-%d}: {len(day_rows):3d} files" + ("  (MISSING)" if not day_rows else ""))
        rows.extend(day_rows)
    df = pd.DataFrame(rows, columns=["url", "filename", "start"])
    df["start_time"] = [str(t) for t in df["start"]]
    df["end_time"] = [str(t + FILE_SECONDS) for t in df["start"]]
    df["date"] = [t.strftime("%Y-%m-%d") for t in df["start"]]
    df = (df.drop(columns="start").drop_duplicates("filename")
            .sort_values("start_time").reset_index(drop=True))
    return df


def plot_daily_coverage(df, start, end):
    all_days = pd.date_range(start, end, freq="D", inclusive="left")
    counts = df.groupby("date").size()
    counts.index = pd.to_datetime(counts.index)
    counts = counts.reindex(all_days, fill_value=0)

    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    colors = np.where(counts.values >= FILES_PER_DAY, "#2a788e", "#e07b39")
    ax.bar(counts.index, counts.values, width=0.85, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(FILES_PER_DAY, color="black", linestyle="--", linewidth=1.5,
               label=f"Full day ({FILES_PER_DAY} files)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Files per day (5-min files)")
    ax.set_ylim(0, FILES_PER_DAY * 1.22)
    ax.set_xlim(all_days[0] - pd.Timedelta(days=1), all_days[-1] + pd.Timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_title(f"OOI Slope Base broadband hydrophone (HYDBBA102), {start} to {end}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_PATH + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved coverage figure to {FIG_PATH}.png / .pdf")


# =============================================================================
# 2. DOWNLOAD + CONVERT
# =============================================================================
def download_file(session, url, dest):
    """Stream url to dest (via .part). Returns bytes written, or 0 if already there."""
    if os.path.exists(dest):
        return 0
    part = dest + ".part"
    for attempt in range(1, 4):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                expected = int(r.headers.get("Content-Length", 0))
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            size = os.path.getsize(part)
            if expected and size != expected:
                raise IOError(f"size {size} != Content-Length {expected}")
            os.replace(part, dest)
            return size
        except (requests.RequestException, IOError) as e:
            if attempt == 3:
                raise
            print(f"  download retry {attempt}/2 for {os.path.basename(dest)} ({e})")
            time.sleep(10 * attempt)


def read_samples(mseed_path):
    """
    Return (original int32 samples, sampling rate). Values are not changed in any way.

    OOI files are split into ~1200 short records whose timestamps jitter by a few ms,
    so merging by time invents gaps and overlaps that cancel out. When the record
    lengths add up to the full 5 minutes, the records are joined in time order instead.
    Only a real shortfall is padded with zeros (by time-based merge) and reported.
    """
    st = read(mseed_path)
    st.sort(["starttime"])
    fs = st[0].stats.sampling_rate
    n_expected = int(round(FILE_SECONDS * fs))
    n_total = sum(tr.stats.npts for tr in st)
    if abs(n_total - n_expected) <= int(0.01 * fs):     # within 10 ms: timing jitter only
        data = np.concatenate([tr.data for tr in st])
    else:
        st.merge(method=1, fill_value=0)
        data = st[0].data
        print(f"  NOTE {os.path.basename(mseed_path)}: {n_total / fs:.1f} s of data, "
              f"gaps zero-filled to {len(data) / fs:.1f} s")
    return data.astype(np.int32, copy=False), fs


def mseed_to_wav(mseed_path, wav_path):
    """Write the original integer samples, unchanged, as a 32-bit PCM WAV."""
    data, fs = read_samples(mseed_path)
    tmp = wav_path + ".part"
    with open(tmp, "wb") as fh:
        wavfile.write(fh, int(fs), data)
    os.replace(tmp, wav_path)
    return fs, len(data) / fs


def wav_name(start_time):
    t = UTCDateTime(start_time)
    return f"{STATION_LABEL}_{t.strftime('%Y%m%d_%H%M%S')}.wav"


def write_raven_list(wav_day_dir, date):
    wavs = sorted(f for f in os.listdir(wav_day_dir) if f.endswith(".wav"))
    list_path = os.path.join(wav_day_dir, f"{STATION_LABEL}_{date}_filelist.txt")
    with open(list_path, "w") as fh:
        fh.write("\n".join(os.path.join(wav_day_dir, f) for f in wavs) + "\n")
    return list_path, len(wavs)


def download_and_convert(session, df):
    sub = df[(df["date"] >= DL_START) & (df["date"] < DL_END)].reset_index(drop=True)
    if sub.empty:
        print("No files listed for the download range.")
        return

    need = len(sub) * (APPROX_MSEED_BYTES + FILE_SECONDS * 64000 * WAV_BITS / 8)
    root_parent = os.path.dirname(os.path.dirname(DATA_ROOT))
    if not os.path.isdir(root_parent):
        sys.exit(f"Folder not found: {root_parent}. Plug in the drive / fix DATA_ROOT and rerun.")
    if not os.access(root_parent, os.W_OK):
        sys.exit(f"Can't write to {root_parent} (read-only, e.g. an NTFS drive on macOS).")
    free = shutil.disk_usage(root_parent).free
    if free < need * 1.1:
        sys.exit(f"Not enough space: need ~{need / 1e9:.0f} GB, {free / 1e9:.0f} GB free.")

    mseed_root = os.path.join(DATA_ROOT, "mseed")
    wav_root = os.path.join(DATA_ROOT, "wav")
    os.makedirs(wav_root, exist_ok=True)
    print(f"\nDownloading + converting {len(sub)} files ({DL_START} to {DL_END}) "
          f"into {DATA_ROOT}  (~{need / 1e9:.0f} GB peak if mseed kept)")

    t0 = time.time()
    got_bytes = 0
    for i, row in sub.iterrows():
        wdir = os.path.join(wav_root, row["date"])
        mdir = os.path.join(mseed_root, row["date"])
        os.makedirs(wdir, exist_ok=True)
        os.makedirs(mdir, exist_ok=True)
        wav_path = os.path.join(wdir, wav_name(row["start_time"]))
        mseed_path = os.path.join(mdir, row["filename"])

        if not os.path.exists(wav_path):
            got_bytes += download_file(session, row["url"], mseed_path)
            mseed_to_wav(mseed_path, wav_path)
        if not KEEP_MSEED and os.path.exists(mseed_path):
            os.remove(mseed_path)

        if (i + 1) % 12 == 0 or i + 1 == len(sub):
            rate = got_bytes / max(time.time() - t0, 1) / 1e6
            print(f"  {i + 1}/{len(sub)} files  |  {got_bytes / 1e9:.2f} GB downloaded  |  {rate:.1f} MB/s")

    for date in sorted(sub["date"].unique()):
        list_path, n = write_raven_list(os.path.join(wav_root, date), date)
        print(f"Raven file list ({n} WAVs): {list_path}")
        mdir = os.path.join(mseed_root, date)
        if not KEEP_MSEED and os.path.isdir(mdir) and not os.listdir(mdir):
            os.rmdir(mdir)


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    session = requests.Session()

    df = get_filepaths(session, LIST_START, LIST_END)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    per_day = df.groupby("date").size()
    n_days = len(list(_days(LIST_START, LIST_END)))
    print(f"\n{len(df)} files listed ({LIST_START} to {LIST_END}), saved to {OUT_CSV}")
    print(f"  complete days: {(per_day >= FILES_PER_DAY).sum()}, "
          f"partial days: {(per_day < FILES_PER_DAY).sum()}, "
          f"missing days: {n_days - len(per_day)}")
    print(f"  approx. total size: {len(df) * APPROX_MSEED_BYTES / 1e9:.0f} GB miniSEED")

    plot_daily_coverage(df, LIST_START, LIST_END)
    download_and_convert(session, df)
