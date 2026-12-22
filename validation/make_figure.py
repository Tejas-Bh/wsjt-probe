#!/usr/bin/env python3
"""make_figure.py -- spread, SNR and Pruhonice foF2/hmF2 against time for the 2026-12-21 overnight run.

    python validation/make_figure.py [out.png] [--single]    # --single: spread panel only

Inputs (validation/data/): overnight_20261221_messages.csv (aggregate.py --out ..._messages.csv),
pruhonice_foF2_20261221.txt, pruhonice_hmF2_20261221.txt (GIRO DIDBase fastchar/getbest; CC-BY-NC-SA 4.0,
credit the PQ052 data provider and the Lowell GIRO Data Center).
"""
import io, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SINGLE = "--single" in sys.argv
sys.argv = [a for a in sys.argv if a != "--single"]
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                          "figures", "spread_vs_ionosonde_20261221%s.png" % ("_single" if SINGLE else ""))
INK, SUB, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"


def giro(fn, col):
    rows = [l for l in open(os.path.join(D, fn)) if not l.startswith("#")]
    d = pd.read_csv(io.StringIO("".join(rows)), sep=r"\s+", names=["t", "cs", col, "qd"])
    d["t"] = pd.to_datetime(d.t)
    return d[d.cs >= 60].set_index("t")[col]


m = pd.read_csv(os.path.join(D, "overnight_20261221_messages.csv"))
m["t"] = pd.to_datetime(m.slot)
ok = m[(m.ok == True) & (m.snr_sym_db > 2)].copy()          # noqa: E712  gate-unbiased range
allok = m[m.ok == True].copy()                              # noqa: E712
ok["b"] = ok.t.dt.floor("30min")
spread = ok.groupby("b").spread_hz.agg(["median", "size"])
spread = spread[spread["size"] >= 5]
allok["b"] = allok.t.dt.floor("30min")
snr = allok.groupby("b").snr_db.median()
f2 = giro("pruhonice_foF2_20261221.txt", "foF2")
h2 = giro("pruhonice_hmF2_20261221.txt", "hmF2")
f2 = f2.resample("30min").median(); h2 = h2.resample("30min").median()
lo, hi = pd.Timestamp("2026-12-21 14:30", tz="UTC"), pd.Timestamp("2026-12-21 22:45", tz="UTC")

def single_panel():
    fig, a = plt.subplots(figsize=(8.2, 4.2))
    a.axvspan(pd.Timestamp("2026-12-21 14:30", tz="UTC"), pd.Timestamp("2026-12-21 16:30", tz="UTC"),
              color="#f1f1f1", zorder=0)
    a.scatter(ok.t, ok.spread_hz, s=9, color=BLUE, alpha=0.18, lw=0, zorder=2)
    a.plot(spread.index, spread["median"], color=BLUE, lw=2, marker="o", ms=5, mec=SURF, mew=1.2, zorder=3)
    for t_, r in spread[spread["size"] <= 12].iterrows():
        a.annotate("n=%d" % r["size"], (t_, r["median"]), xytext=(0, -15), textcoords="offset points", ha="center",
                   fontsize=8, color=SUB)
    a.text(pd.Timestamp("2026-12-21 14:35", tz="UTC"), 0.325,
           "Pruhonice F2 collapse: foF2 4.9 -> 2.7 MHz,\nhmF2 205 -> 285 km", fontsize=8, color=SUB, va="top")
    a.set_ylim(0, 0.34); a.set_xlim(lo, hi)
    a.set_ylabel("Doppler spread (Hz)")
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    for sp_ in ("top", "right", "left"):
        a.spines[sp_].set_visible(False)
    a.tick_params(length=0)
    a.xaxis.set_major_locator(mdates.HourLocator(interval=1)); a.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    a.set_xlabel("UTC hour, 21 Dec 2026")
    fig.suptitle("Doppler spread dropped shortly after the F2 layer collapsed\n"
                 "40 m WSPR, GPS-locked KiwiSDR in Central Europe\nDots are messages; line is the 30-min median (symbol SNR > 2 dB)",
                 x=0.01, ha="left", fontsize=10.5, color=INK, y=0.99)
    fig.text(0.01, 0.01, "Bins with n <= 12 labelled; 3 messages above 0.34 Hz off scale. Ionosonde: GIRO DIDBase, PQ052 Pruhonice "
             "(CC-BY-NC-SA 4.0).\nThe reflection points of the WSPR paths differ from Pruhonice.", fontsize=7.5, color=SUB)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print(OUT)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF})
if SINGLE:
    single_panel()
    sys.exit(0)
fig, ax = plt.subplots(4, 1, figsize=(8.2, 8.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1, 1, 1]})


def panel(a, x, y, color, ylabel, title, ylim=None):
    a.plot(x, y, color=color, lw=2, marker="o", ms=5, mec=SURF, mew=1.2, zorder=3)
    a.set_ylabel(ylabel)
    a.set_title(title, loc="left", fontsize=10, color=INK, pad=4)
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.tick_params(length=0)
    if ylim: a.set_ylim(*ylim)
    a.axvspan(pd.Timestamp("2026-12-21 14:30", tz="UTC"), pd.Timestamp("2026-12-21 16:30", tz="UTC"),
              color="#f1f1f1", zorder=0)


a = ax[0]
a.scatter(ok.t, ok.spread_hz, s=9, color=BLUE, alpha=0.18, lw=0, zorder=2)
panel(a, spread.index, spread["median"], BLUE, "Hz", "Doppler spread: each dot a message, line the 30-min median (symbol SNR > 2 dB)", (0, 0.34))
for t_, r in spread[spread["size"] <= 12].iterrows():
    a.annotate("n=%d" % r["size"], (t_, r["median"]), xytext=(0, -15), textcoords="offset points", ha="center",
               fontsize=8, color=SUB)
panel(ax[1], snr.index, snr.values, ORANGE, "dB", "Median reported SNR of decoded spots (2500 Hz)")
panel(ax[2], f2.index, f2.values, AQUA, "MHz", "Pruhonice foF2")
panel(ax[3], h2.index, h2.values, VIOLET, "km", "Pruhonice hmF2")
ax[3].set_xlim(lo, hi)
ax[3].xaxis.set_major_locator(mdates.HourLocator(interval=1)); ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%H"))
ax[3].set_xlabel("UTC hour, 21 Dec 2026")
ax[2].text(pd.Timestamp("2026-12-21 14:35", tz="UTC"), ax[2].get_ylim()[0] + 0.1, "F2 collapse", fontsize=8, color=SUB, va="bottom")
fig.suptitle("Doppler spread dropped shortly after the F2 layer collapsed\n40 m WSPR, GPS-locked KiwiSDR in Central Europe, 21 Dec 2026",
             x=0.01, ha="left", fontsize=12, color=INK, y=0.995)
fig.text(0.01, 0.005, "Bins with n <= 12 messages are labelled; 3 messages above 0.34 Hz are off the scale. Ionosonde: GIRO DIDBase, PQ052 Pruhonice\n"
         "(CC-BY-NC-SA 4.0), autoscaled, confidence >= 60. The reflection points of the WSPR paths differ from Pruhonice.", fontsize=7.5, color=SUB)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=170)
print(OUT)
