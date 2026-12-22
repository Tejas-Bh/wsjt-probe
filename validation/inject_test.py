#!/usr/bin/env python3
"""
inject_test.py -- does the Doppler estimator recover a KNOWN channel through the REAL pipeline?

Builds a 120 s WSPR slot of noise plus one injected WSPR transmission whose channel is known
exactly, then calls slot_pipeline.process_slot (wsprd decode -> wsprcode symbols -> alignment ->
pilot -> dechirp -> ML fit). A trial wsprd cannot decode counts as "not decoded", not dropped.

Channel model: one or more rays, each a Rayleigh-fading process with a Gaussian Doppler spectrum
(std sigma_i, mean offset m_i, power fraction p_i), plus an optional linear drift of the whole
signal. The truth the estimator is compared with:
    sigma_eq = sqrt( sum p_i (sigma_i^2 + m_i^2) - (sum p_i m_i)^2 )   (std of the combined spectrum)
    fd_true  = sum p_i m_i                                              (power-weighted mean Doppler)
    freq     = f_sig + fd_true + drift * (mid-transmission time)        (absolute, audio Hz)

Scenarios (--scenario):
    spread  single ray, sigma in --sigma, no drift          (default; the original test)
    drift   single ray, sigma in --sigma, drift in --drift (Hz/min): is drift removal safe, and does
            it absorb real fading when there is no drift (the 'dechirp bias')?
    tworay  two rays (ordinary/extraordinary-like): equal-ish power, each sigma 0.03, separated by
            --split Hz. The combined spectrum is not Gaussian; what does the fit report?

--noise-bank DIR uses real Kiwi noise from make_noise_bank.py (scaled by its measured local noise
density to the requested SNR in 2500 Hz); without it the noise is synthetic white Gaussian.
"""

import argparse
import csv
import glob
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.signal as sps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wsjtx_io as w                      # noqa: E402
from modes import WSPR                    # noqa: E402
from probe_config import load_config      # noqa: E402
from slot_pipeline import process_slot   # noqa: E402

FS = 12000
MESSAGE = "K1ABC FN42 37"
MID_S = WSPR.n_symbols * WSPR.symbol_s / 2.0          # mid-transmission, seconds after the start


def fading(sigma, n_out, rng, fs=FS, rate=100.0, span_s=480.0):
    """Unit-power complex Gaussian process with Gaussian Doppler PSD of std `sigma` Hz.
    Generated at a low rate over a 4x longer span (no circular-wrap artefacts) and interpolated."""
    if sigma <= 0:
        return np.ones(n_out, dtype=complex)
    n = int(rate * span_s)
    f = np.fft.fftfreq(n, 1.0 / rate)
    amp = np.exp(-f ** 2 / (4.0 * sigma ** 2))
    X = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * amp
    x = np.fft.ifft(X)
    start = int(rng.integers(0, n - int(rate * n_out / fs) - 1))
    seg = x[start:start + int(round(rate * n_out / fs)) + 1]
    seg = seg / np.sqrt(np.mean(np.abs(seg) ** 2))
    up = sps.resample_poly(seg, int(fs // rate), 1)[:n_out]
    return up / np.sqrt(np.mean(np.abs(up) ** 2))


def truth(rays):
    p = np.array([r[0] for r in rays], float)
    p = p / p.sum()
    s = np.array([r[1] for r in rays], float)
    m = np.array([r[2] for r in rays], float)
    fd = float(np.sum(p * m))
    return float(np.sqrt(np.sum(p * (s ** 2 + m ** 2)) - fd ** 2)), fd


def make_slot(rays, snr_db, f_sig, dt_true, drift_hz_per_min, rng, noise=None):
    """noise: None (white Gaussian) or (iq_array, n0_per_hz) from the noise bank."""
    n = int(WSPR.slot_s * FS)
    sym = w.wsprcode_symbols(MESSAGE)
    ref = w.reference_baseband(sym, WSPR, FS, n)          # tone-set centre at 0 Hz, starts at sample 0
    s0 = int(round((1.0 + dt_true) * FS))                 # WSPR starts 1 s into the even minute
    m = n - s0
    t = np.arange(m) / FS
    p = np.array([r[0] for r in rays], float)
    p = p / p.sum()
    chan = np.zeros(m, dtype=complex)
    for pi, (_, sg, mo) in zip(p, rays):
        chan += np.sqrt(pi) * fading(sg, m, rng) * np.exp(2j * np.pi * mo * t)
    ph = 2 * np.pi * (f_sig * t + 0.5 * (drift_hz_per_min / 60.0) * t ** 2)
    sig = np.zeros(n, dtype=complex)
    sig[s0:] = ref[:m] * chan * np.exp(1j * ph)
    p_sig = np.mean(np.abs(sig[s0:]) ** 2)
    n0_target = p_sig / 2500.0 / 10 ** (snr_db / 10.0)    # noise power per Hz for SNR in 2500 Hz
    if noise is None:
        # complex white noise of variance s2 has density s2 / FS per Hz
        nz = np.sqrt(n0_target * FS / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    else:
        iq, n0 = noise
        nz = iq[:n].astype(complex) * np.sqrt(n0_target / n0)
    return (sig + nz).astype(np.complex64)


def scenario_rays(sc, sigma, split):
    if sc == "tworay":
        return [(0.55, 0.03, -split / 2), (0.45, 0.03, +split / 2)]
    return [(1.0, sigma, 0.0)]


def run_trial(job):
    sc, sigma, snr, drift, split, seed, cfg, noise_path = job
    rng = np.random.default_rng(seed)
    f_sig = round(1500.0 + rng.uniform(-100, 100), 3) + rng.uniform(-0.4, 0.4)
    dt_true = rng.uniform(-0.4, 0.4)
    rays = scenario_rays(sc, sigma, split)
    sig_eq, fd_true = truth(rays)
    noise = None
    if noise_path:
        z = np.load(noise_path)
        noise = (z["iq"], float(z["n0"]))
    iq = make_slot(rays, snr, f_sig, dt_true, drift, rng, noise)
    out = tempfile.mkdtemp(prefix="inj_")
    cfg = json.loads(json.dumps(cfg))
    cfg["analysis"].update(out_dir=out, save_iq=False)
    res = process_slot(np.zeros(1), iq, 1_700_000_040.0, cfg)   # an even minute
    row = dict(scenario=sc, sigma_true=sigma, sigma_eq=sig_eq, snr_true=snr, drift_true=drift, split=split,
               noise="bank" if noise_path else "white", seed=seed, decoded=0, ok="", sigma_est="",
               freq_err_hz="", drift_est="", drift_removed="", llr="")
    freq_true = f_sig + fd_true + drift / 60.0 * MID_S
    if res["file"]:
        for e in json.load(open(res["file"])):
            r = e["radar_analysis"]
            if "error" in r or r["message"]["message"].split()[0] != "K1ABC":
                continue
            q, c = r["quality"], r["channel"]
            row.update(decoded=1, ok=int(q["ok"]), llr=q["llr"], drift_est=q["drift_hz_per_min"],
                       drift_removed=int(q["drift_removed"]))
            if c["doppler_spread_hz"] is not None:
                row["sigma_est"] = c["doppler_spread_hz"]
                row["freq_err_hz"] = c["freq_hz"] - freq_true
    return row


def jobs_for(a, cfg, bank):
    jobs = []
    k = 0
    snrs = [float(x) for x in a.snr.split(",")]
    if a.scenario == "spread":
        grid = [(float(s), 0.0, 0.0) for s in a.sigma.split(",")]
    elif a.scenario == "drift":
        grid = [(float(s), float(d), 0.0) for s in a.sigma.split(",") for d in a.drift.split(",")]
    else:
        grid = [(0.03, 0.0, float(x)) for x in a.split.split(",")]
    for sigma, drift, split in grid:
        for q in snrs:
            for r in range(a.reps):
                k += 1
                jobs.append((a.scenario, sigma, q, drift, split, 1000 * k + r, cfg,
                             bank[(k + r) % len(bank)] if bank else None))
    return jobs


def summarise(rows):
    keyf = lambda r: (r["sigma_true"], r["drift_true"], r["split"], r["snr_true"])
    keys = sorted({keyf(r) for r in rows})
    print("\nnoise=%s scenario=%s" % (rows[0]["noise"], rows[0]["scenario"]))
    print("sig_true drift split   snr | dec  ok | sigma_eq  est median [min,max] | med|freq err| Hz | drift removed, est med")
    for k in keys:
        g = [r for r in rows if keyf(r) == k]
        dec = [r for r in g if r["decoded"]]
        est = np.array([r["sigma_est"] for r in dec if r["sigma_est"] != ""], float)
        fe = np.array([r["freq_err_hz"] for r in dec if r["freq_err_hz"] != ""], float)
        dr = [r for r in dec if r["drift_removed"] != ""]
        ok = sum(int(r["ok"] or 0) for r in dec)
        if len(est):
            print("%7.3f %5.2f %5.2f %5.0f | %d/%d %2d | %7.3f   %7.3f [%.3f,%.3f] | %.3f | %d/%d, %+.2f" % (
                k[0], k[1], k[2], k[3], len(dec), len(g), ok, g[0]["sigma_eq"], np.median(est), est.min(),
                est.max(), np.median(np.abs(fe)), sum(int(r["drift_removed"]) for r in dr), len(dr),
                np.median([r["drift_est"] for r in dr])))
        else:
            print("%7.3f %5.2f %5.2f %5.0f | %d/%d %2d | -" % (k[0], k[1], k[2], k[3], len(dec), len(g), ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "config.toml"))
    ap.add_argument("--scenario", default="spread", choices=["spread", "drift", "tworay"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--snr", default="-12,-18,-24")
    ap.add_argument("--sigma", default="0,0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--drift", default="0,0.05,0.15,0.4", help="Hz/min (drift scenario)")
    ap.add_argument("--split", default="0.1,0.2,0.4", help="ray separation Hz (tworay scenario)")
    ap.add_argument("--noise-bank", default=None, help="dir of make_noise_bank.py output (real Kiwi noise)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["channel"].update(mode="wspr", decoder="wsjtx", dial_khz=7038.6)
    bank = sorted(glob.glob(os.path.join(a.noise_bank, "*.npz"))) if a.noise_bank else None
    jobs = jobs_for(a, cfg, bank)
    out = a.out or os.path.join(os.path.dirname(__file__), "inject_%s_%s.csv" % (
        a.scenario, "bank" if bank else "white"))
    print("%d trials, noise=%s" % (len(jobs), "bank (%d slots)" % len(bank) if bank else "white"), flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, row in enumerate(ex.map(run_trial, jobs)):
            rows.append(row)
            if k % 10 == 0:
                print("  %d/%d" % (k + 1, len(jobs)), flush=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        wr.writeheader()
        wr.writerows(rows)
    summarise(rows)


if __name__ == "__main__":
    main()
