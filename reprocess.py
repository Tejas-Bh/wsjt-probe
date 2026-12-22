#!/usr/bin/env python3
"""reprocess.py -- re-run the pipeline on slots saved with save_iq = true.

    python reprocess.py config.toml iq/wspr_iq_*.npz [--out data_reproc]
"""
import sys
import numpy as np
from probe_config import load_config
from slot_pipeline import process_slot


def main(argv):
    out = "data_reproc"
    if "--out" in argv:
        i = argv.index("--out"); out = argv[i + 1]; del argv[i:i + 2]
    cfg = load_config(argv[0])
    cfg["analysis"]["out_dir"] = out
    cfg["analysis"]["save_iq"] = False
    for f in argv[1:]:
        z = np.load(f)
        print(process_slot(z["audio"], z["iq"], float(z["slot_utc"]), cfg))


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 2 else sys.exit(__doc__)
