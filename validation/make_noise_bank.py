#!/usr/bin/env python3
"""
make_noise_bank.py -- turn saved Kiwi slots into REAL noise for inject_test.py.

The saved IQ covers about +/-5 kHz around the dial; WSPR sits at +1.4..1.6 kHz. For each slot we
look for windows elsewhere in the passband that contain no strong carrier, mix the window centre
to 1500 Hz (where inject_test puts its signal) and save it with its measured local noise density.
What is kept (and what white Gaussian noise lacks): the receiver's real noise colouring, impulsive
atmospheric/man-made noise, weak spurs, AGC/level wander. What is NOT kept: signals in the window
are rejected (>CARRIER_DB above the window median), so this is slightly cleaner than a random
slice of the band.

    python validation/make_noise_bank.py data/ota_20261204/iq data/ota_20261221/iq --per-slot 2
"""

import argparse
import glob
import os
import sys

import numpy as np
import scipy.signal as sps

FS = 12000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_bank")
HALF = 150.0          # window half-width (Hz): the c2 / alignment machinery looks at +/-187 Hz
CARRIER_DB = 15.0     # reject windows with a line this far above the window median
PASSBAND = 4600.0     # stay inside the Kiwi IQ passband (+/-5 kHz, edges roll off)


def clean_windows(iq, want):
    f, P = sps.welch(iq, FS, nperseg=24000, return_onesided=False)
    o = np.argsort(f)
    f, P = f[o], P[o]
    db = 10 * np.log10(P + 1e-30)
    cands = []
    for c in np.arange(-PASSBAND + HALF + 40, PASSBAND - HALF - 40, 100.0):
        if abs(c - 1500.0) < 450.0:                  # the real WSPR sub-band (and its skirts)
            continue
        m = np.abs(f - c) <= HALF
        w = db[m]
        cands.append((np.max(w) - np.median(w), c, np.median(w)))
    cands.sort()
    chosen = []
    for score, c, med in cands:
        if score > CARRIER_DB:
            break
        if all(abs(c - c2) > 2 * HALF + 100 for c2, _ in chosen):
            chosen.append((c, score))
        if len(chosen) >= want:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--per-slot", type=int, default=2)
    ap.add_argument("--max-slots", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for d in a.dirs for f in glob.glob(os.path.join(d, "*.npz")))
    step = max(1, len(files) // a.max_slots)
    files = files[::step][:a.max_slots]
    n = 0
    for fp in files:
        iq = np.load(fp)["iq"].astype(np.complex128)
        t = np.arange(len(iq)) / FS
        for c, score in clean_windows(iq, a.per_slot):
            x = iq * np.exp(-2j * np.pi * (c - 1500.0) * t)          # window centre -> 1500 Hz
            f, P = sps.welch(x, FS, nperseg=24000, return_onesided=False, scaling="density")
            m = np.abs(f - 1500.0) <= 100.0
            n0 = float(np.mean(P[m]))                                  # power per Hz, complex
            re = x.real
            kurt = float(np.mean((re - re.mean()) ** 4) / np.var(re) ** 2)
            name = os.path.join(OUT, "%s_c%+d.npz" % (os.path.basename(fp)[:-4], int(c)))
            np.savez(name, iq=x.astype(np.complex64), n0=n0, src=os.path.basename(fp), centre=c)
            print("%-60s centre %+6.0f Hz  line %.1f dB over median  kurtosis %.2f (gauss 3.00)" % (
                os.path.basename(name), c, score, kurt))
            n += 1
    print("%d noise slots in %s" % (n, OUT))


if __name__ == "__main__":
    main()
