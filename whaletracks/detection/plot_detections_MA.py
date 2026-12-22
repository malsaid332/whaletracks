#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 15:08:29 2026

@author: mariamalsaid
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Load and filter detections
df = pd.read_csv("HYS14_HDH_3month.csv")
filtered = df[df["peak_signal"] > 1000].copy()
filtered["peak_time"] = pd.to_datetime(filtered["peak_time"], utc=True)

# Plot histogram over time (e.g., 24 bins = 5-minute bins for a 2-hour file)
plt.figure(figsize=(10, 4))
plt.hist(filtered["peak_time"], bins=24, edgecolor="black", color="steelblue")
plt.title(f"Fin Whale Detections Over Time (peak_signal > 1000, n={len(filtered)})")
plt.xlabel("Time (UTC)")
plt.ylabel("Number of Detections")
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
