#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Corrected Avg S_t extractor (v3)
- PEI: robust line-by-line parsing (handles inconsistent columns)
- Baselines: pick CSV closest to target budget
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

# ====================== 路径 ======================
pei_dirs = {
    60:   "ckpt_phase3/with_regulation",
    360:  "interationsData/with_regulation-360",
    1200: "interationsData/with_regulation1200",
}

baseline_search_dirs = {
    "Plan-and-Act": [
        "ckpt_plan_and_act_comparison",
        "interationsData/ckpt_plan_and_act_comparison-360",
        "interationsData/ckpt_plan_and_act_comparison-1200",
    ],
    "Odyssey": [
        "ckpt_odyssey_comparison",
        "interationsData/ckpt_odyssey_comparison-360",
        "interationsData/ckpt_odyssey_comparison-1200",
    ],
    "Voyager": [
        "ckpt_voyager_baseline",
        "interationsData/ckpt_voyager_baseline-360",
        "interationsData/ckpt_voyager_baseline-1200",
    ],
    "Reflexion": [
        "ckpt_reflexion_comparison",
        "interationsData/ckpt_reflexion_comparison-360",
        "interationsData/ckpt_reflexion_comparison-1200",
    ],
    "ReAct": [
        "ckpt_react_comparison",
        "interationsData/ckpt_react_comparison-360",
        "interationsData/ckpt_react_comparison-1200",
    ],
}

METHODS = ["PEI", "Plan-and-Act", "Odyssey", "Voyager", "Reflexion", "ReAct"]

def find_best_csv(directories, target_rows):
    candidates = []
    for d in directories:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.endswith(".csv"):
                continue
            if "metrics" not in f.lower() and "complexity" not in f.lower():
                continue
            path = os.path.join(d, f)
            try:
                n = sum(1 for _ in open(path)) - 1
                candidates.append((path, n, abs(n - target_rows)))
            except:
                continue
    if not candidates:
        return None, 0
    candidates.sort(key=lambda x: (0 if x[1] >= target_rows else 1, x[2]))
    return candidates[0][0], candidates[0][1]

def load_baseline_st(directories, target_rows):
    path, n = find_best_csv(directories, target_rows)
    if path is None:
        return np.nan, 0, "NOT FOUND"
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return np.nan, n, f"READ_ERROR: {e}"

    col = None
    for c in df.columns:
        if str(c).lower() in ["s_t", "st", "stability", "stability_score"]:
            col = c
            break
    if col is None:
        numeric = df.select_dtypes(include=[np.number])
        for c in numeric.columns:
            m = numeric[c].mean()
            if 0.3 <= m <= 1.0:
                col = c
                break
    if col is None:
        return np.nan, n, path

    s = df[col].values[:target_rows].astype(float)
    return float(np.nanmean(s)), len(s), path

def extract_pei_st(directory, target_rows):
    """逐行解析，兼容字段数量不一致的情况"""
    path = os.path.join(directory, "complexity_regulation.csv")
    if not os.path.exists(path):
        csvs = list(Path(directory).glob("*.csv"))
        if not csvs:
            return np.nan, 0, "NOT FOUND"
        path = str(csvs[0])

    st_list = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            floats = []
            for p in parts:
                try:
                    floats.append(float(p))
                except:
                    pass
            # 候选：落在合理稳定性区间的值
            cands = [v for v in floats if 0.40 <= v <= 1.05]
            if cands:
                # 取最后一个合理值（通常稳定性在较后位置）
                st_list.append(cands[-1])
            else:
                st_list.append(np.nan)

    arr = np.array(st_list, dtype=float)

    # 前向填充 NaN
    mask = np.isnan(arr)
    if mask.any():
        idx = np.where(~mask, np.arange(len(arr)), 0)
        np.maximum.accumulate(idx, out=idx)
        arr = arr[idx]

    if len(arr) > target_rows:
        arr = arr[:target_rows]

    return float(np.nanmean(arr)), len(arr), path

# ====================== 主程序 ======================
if __name__ == "__main__":
    results = {m: {} for m in METHODS}
    details = {m: {} for m in METHODS}

    for n_iter in [60, 360, 1200]:
        print(f"\n===== {n_iter} iterations =====")

        # PEI
        mean_st, n, path = extract_pei_st(pei_dirs[n_iter], n_iter)
        results["PEI"][n_iter] = mean_st
        details["PEI"][n_iter] = (n, path)
        print(f"PEI              : {mean_st:.4f}  (used n={n})  ← {path}")

        # Baselines
        for m in ["Plan-and-Act", "Odyssey", "Voyager", "Reflexion", "ReAct"]:
            mean_st, n, path = load_baseline_st(baseline_search_dirs[m], n_iter)
            results[m][n_iter] = mean_st
            details[m][n_iter] = (n, path)
            print(f"{m:15s}: {mean_st:.4f}  (used n={n})  ← {os.path.basename(str(path))}")

    print("\n\n========== FINAL SUMMARY ==========")
    print(f"{'Method':15s} | {'60':>8s} | {'360':>8s} | {'1200':>8s}")
    print("-" * 50)
    for m in METHODS:
        print(f"{m:15s} | {results[m][60]:8.4f} | {results[m][360]:8.4f} | {results[m][1200]:8.4f}")

    print("\n========== File used for each ==========")
    for m in METHODS:
        print(f"\n{m}:")
        for n_iter in [60, 360, 1200]:
            n, path = details[m][n_iter]
            print(f"  {n_iter:4d}: n={n:4d}  {path}")