#!/usr/bin/env python3
"""
noise_llr.py -- LLR distribution of the FULL estimator (alignment search + pilot + joint fit) on
REAL Kiwi noise with no signal in it: calibrates modes.WSPR.llr_min (the 'signal present' gate).

    python validation/noise_llr.py --trials 36 --workers 3
"""
import argparse, glob, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import channel_estimator as ce      # noqa: E402
import wsjtx_io as w                # noqa: E402
from modes import WSPR              # noqa: E402

FS = 12000


def trial(job):
    path, seed = job
    rng = np.random.default_rng(seed)
    iq = np.load(path)["iq"].astype(complex)
    sym = rng.integers(0, 4, WSPR.n_symbols)
    ref = w.reference_baseband(sym, WSPR, FS, len(iq))
    rx = w.isolate_iq(iq, 1500.0 + rng.uniform(-80, 80), 30.0, FS)
    est = ce.estimate_channel(rx, ref, FS, rng.uniform(-0.4, 0.4), spec=WSPR)
    return est["quality"]["llr"], est["quality"]["two_ray"] if "two_ray" in est["quality"] else False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=36)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    bank = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_bank", "*.npz")))
    jobs = [(bank[i % len(bank)], 7000 + i) for i in range(a.trials)]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(trial, jobs))
    llr = np.array([r[0] for r in res])
    print("noise-only LLR through the full estimator, n=%d: p50 %.1f p90 %.1f p99 %.1f max %.1f  (llr_min=%.0f; "
          "exceeding it: %d)" % (len(llr), *np.percentile(llr, [50, 90, 99]), llr.max(), WSPR.llr_min,
                                  int((llr > WSPR.llr_min).sum())))
