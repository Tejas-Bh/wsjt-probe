#!/usr/bin/env python3
"""
z_sim.py -- fast calibration of channel_estimator.fit_channel on SYNTHETIC SYMBOL SERIES
(no wsprd, no IQ): z[k] = mean over symbol k of  sum_i sqrt(p_i) fading_i * exp(j 2 pi m_i t) * drift ramp
plus complex noise of the right per-symbol variance. Hundreds of trials in minutes, so it is used to
calibrate TWO_RAY_DELTA (false two-ray rate on single-ray data) and to measure bias/resolution.
The full-pipeline check (inject_test.py) is the final word; this only tunes.

    python validation/z_sim.py noise                 # noise-only LLR distribution (calibrates llr_min)
    python validation/z_sim.py single                # single-ray: bias, drift error, false two-ray rate
    python validation/z_sim.py tworay                # two rays: detection, recovered sigma_eq
"""
import os
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import channel_estimator as ce      # noqa: E402
from modes import WSPR              # noqa: E402
from inject_test import fading, truth   # noqa: E402

FSL = 1000.0     # low simulation rate (Hz)


def gen_z(rays, drift_hz_per_min, snr_2500, rng, fd_off=0.0, K=162, noise_only=False):
    T = WSPR.symbol_s
    L = int(round(T * FSL))
    n = K * L
    t = np.arange(n) / FSL
    tmid = n / FSL / 2
    p = np.array([r[0] for r in rays], float)
    p = p / p.sum()
    chan = np.zeros(n, dtype=complex)
    for pi, (_, sg, mo) in zip(p, rays):
        chan += np.sqrt(pi) * fading(sg, n, rng, fs=FSL) * np.exp(2j * np.pi * mo * t)
    chan *= np.exp(2j * np.pi * fd_off * t) * np.exp(1j * np.pi * (drift_hz_per_min / 60.0) * (t - tmid) ** 2)
    z = chan.reshape(K, L).mean(axis=1)
    var = 1.0 / (2500.0 * T * 10 ** (snr_2500 / 10.0))      # complex noise variance per symbol (P = 1)
    nz = np.sqrt(var / 2) * (rng.standard_normal(K) + 1j * rng.standard_normal(K))
    return nz if noise_only else z + nz


def trial(job):
    kind, rays, drift, snr, seed = job
    rng = np.random.default_rng(seed)
    z = gen_z(rays, drift, snr, rng, fd_off=rng.uniform(-0.2, 0.2), noise_only=(kind == "noise"))
    f = ce.fit_channel(z, WSPR, try_two_ray=(kind != "noise"))
    return kind, rays, drift, snr, f


def run(jobs, workers=3):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(trial, jobs, chunksize=2))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "single"
    jobs = []
    if which == "noise":
        jobs = [("noise", [(1.0, 0.05, 0.0)], 0.0, -30, 5000 + i) for i in range(120)]
        res = run(jobs)
        llr = np.array([r[4]["llr"] for r in res if r[4]])
        print("noise-only LLR (5-param drift fit), n=%d: p50 %.1f p90 %.1f p99 %.1f max %.1f" % (
            len(llr), *np.percentile(llr, [50, 90, 99]), llr.max()))
    elif which == "single":
        k = 0
        for sg in (0.03, 0.1):
            for dr in (0.0, 0.15):
                for snr in (-15, -22):
                    for _ in range(8):
                        k += 1
                        jobs.append(("single", [(1.0, sg, 0.0)], dr, snr, 100 + k))
        res = run(jobs)
        print("sig  drift  snr | n | sigma median [p10,p90] | drift est med (err p10,p90) | false two-ray | dNLL med/p90")
        for sg in (0.03, 0.1):
            for dr in (0.0, 0.15):
                for snr in (-15, -22):
                    g = [r[4] for r in res if r[1][0][1] == sg and r[2] == dr and r[3] == snr and r[4]]
                    se = np.array([x["sigma_hz"] for x in g]); de = np.array([x["drift_hz_per_min"] - dr for x in g])
                    dn = np.array([x["delta_nll_two_ray"] for x in g])
                    print("%.2f %5.2f %4d | %d | %.3f [%.3f,%.3f] | %+.3f (%+.3f,%+.3f) | %d/%d | %.1f/%.1f" % (
                        sg, dr, snr, len(g), np.median(se), *np.percentile(se, [10, 90]), np.median(de),
                        *np.percentile(de, [10, 90]), sum(x["two_ray"] for x in g), len(g),
                        np.median(dn), np.percentile(dn, 90)))
    else:
        k = 0
        for split in (0.08, 0.15, 0.25, 0.4):
            for snr in (-15, -22):
                for _ in range(6):
                    k += 1
                    jobs.append(("tworay", [(0.55, 0.03, -split / 2), (0.45, 0.03, split / 2)], 0.0, snr, 900 + k))
        res = run(jobs)
        print("split snr | n | detected | sigma_eq true | est median [p10,p90] | split est med | single-model sigma med")
        for split in (0.08, 0.15, 0.25, 0.4):
            for snr in (-15, -22):
                g = [r[4] for r in res if abs(r[1][1][2] * 2 - split) < 1e-9 and r[3] == snr and r[4]]
                se = np.array([x["sigma_hz"] for x in g])
                sp = [x["ray_split_hz"] for x in g if x["two_ray"]]
                teq = truth([(0.55, 0.03, -split / 2), (0.45, 0.03, split / 2)])[0]
                print("%.2f %4d | %d | %d/%d | %.3f | %.3f [%.3f,%.3f] | %s | %.3f" % (
                    split, snr, len(g), sum(x["two_ray"] for x in g), len(g), teq, np.median(se),
                    *np.percentile(se, [10, 90]), "%.3f" % np.median(sp) if sp else "-",
                    np.median([x["sigma_single_hz"] for x in g])))
