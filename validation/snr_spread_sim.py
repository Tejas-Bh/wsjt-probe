#!/usr/bin/env python3
"""snr_spread_sim.py -- does the estimator's snr_sym_db depend on the true spread, and does the estimated spread
depend on snr_sym_db? Synthetic symbol series (z_sim.gen_z), single ray, no drift, ok gate = llr >= 15.

    python validation/snr_spread_sim.py [trials_per_cell]
"""
import os, sys, multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_estimator as ce
from modes import WSPR
from z_sim import gen_z

SIGS = (0.02, 0.05, 0.10, 0.20)
SNRS = tuple(int(x) for x in os.environ.get("SNRS", "-14,-18,-22,-26").split(","))


def trial(job):
    sg, snr, seed = job
    rng = np.random.default_rng(seed)
    z = gen_z([(1.0, sg, 0.0)], 0.0, snr, rng, fd_off=rng.uniform(-0.2, 0.2))
    f = ce.fit_channel(z, WSPR, try_two_ray=False)
    return sg, snr, f


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [(sg, snr, 7000 + 1000 * i + j) for i, sg in enumerate(SIGS) for snr in SNRS for j in range(n)]
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(trial, jobs, chunksize=2))
    print("true_sigma snr2500 | n  ok | snr_sym med [p10,p90] | sigma_est med [p10,p90] (ok only) | sigma_est med (all)")
    for sg in SIGS:
        for snr in SNRS:
            g = [r[2] for r in res if r[0] == sg and r[1] == snr and r[2]]
            ok = [x for x in g if x["llr"] >= 15]
            ss = np.array([x["snr_sym_db"] for x in g])
            se = np.array([x["sigma_hz"] for x in ok]) if ok else np.array([np.nan])
            sa = np.array([x["sigma_hz"] for x in g])
            print("%.2f %5d | %2d %2d | %5.1f [%5.1f,%5.1f] | %.3f [%.3f,%.3f] | %.3f" % (
                sg, snr, len(g), len(ok), np.median(ss), *np.percentile(ss, [10, 90]),
                np.nanmedian(se), *np.nanpercentile(se, [10, 90]), np.median(sa)))
