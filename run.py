import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_dataset
from eval_lib import (TabDat, eval_classify, eval_regression,
                       save_json, load_json)
from gtcoder_train import GTCoderSynth

RESULTS = "results/result.json"

def load_cached():
    return load_json(RESULTS) if os.path.exists(RESULTS) else {}

def make_synths(tab, epochs, n_syn=0, dsname=None):
    label = tab.label
    during = tab.dis_cols
    is_cls = label in during or label in tab.dis_cols
    s = {}
    if n_syn < 500:
        bs = 32
    elif n_syn < 5000:
        bs = 256
    else:
        bs = 512
    s = GTCoderSynth(tab, epochs=epochs,
                    batch=bs,
                    label_col=tab.label)
    return s

def run(dsname, epochs=None, max_rows=None):
    df, con, dis, label = load_dataset()
    if dsname == "news":
        tab = TabDat(df, con, dis, "hl_amp")
        label_kind = "regression"
    else:
        tab = TabDat(df, con, dis, label)
        label_kind = "classification"
    tr, te = tab.split()
    n_syn = len(tr)
    if max_rows:
        tr = tr.head(max_rows)
        n_syn = len(tr)

    out = {}
    tag = f"{dsname}/GTCoder"
    cache = load_cached()
    if tag in cache:
        print(f"[skip cached] {tag}")
        out["GTCoder"] = cache[tag]
        continue

    synths = make_synths(tab, epochs,
                                n_syn=n_syn,
                                dsname=dsname)
    synths.fit(tr)
    syn = synths.sample(n_syn)
    print(f"[done fitting] {tag}")
    if label_kind == "regression":
        r2 = eval_regression(syn, te, tab.con_cols, tab.label)
        out["GTCoder"] = {"r2": r2}
        print(f"  -> {tag}: r2={r2:.3f}")
    else:
        ma, we = eval_classify(syn, te, tab.con_cols,
                                tab.dis_cols, tab.label)
        out["GTCoder"] = {"ma": ma, "we": we}
        print(f"  -> {tag}: ma={ma:.3f} we={we:.3f}")
    cache = load_cached()
    cache[tag] = out["GTCoder"]
    save_json(cache, RESULTS)

def main():
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out", default=RESULTS,
                    help="result JSON path (default: %(default)s)")
    args = ap.parse_args()
    RESULTS = args.out
    os.makedirs(os.path.dirname(RESULTS) or ".", exist_ok=True)
    run(args.dataset, epochs=args.epochs,
            max_rows=args.max_rows)

if __name__ == "__main__":
    main()
