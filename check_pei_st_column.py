#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Check PEI complexity_regulation.csv structure to identify the real S_t column
"""

import os
import json

os.chdir(os.path.expanduser("~/Voyager"))

print("=" * 60)
print("PEI S_t Column Diagnosis")
print("=" * 60)

csv_path = "ckpt_phase3/with_regulation/complexity_regulation.csv"

print("\n===== 前 3 行原始内容 =====")
with open(csv_path) as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        print(line.rstrip())

print("\n===== 前 5 行所有字段（带索引） =====")
with open(csv_path) as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        parts = line.strip().split(",")
        print(f"\n--- Line {i+1} (total fields: {len(parts)}) ---")
        for j, p in enumerate(parts):
            try:
                v = float(p)
                mark = ""
                if 0.40 <= v <= 1.05:
                    mark = "  <-- candidate (0.40~1.05)"
                print(f"  [{j:2d}] {v}{mark}")
            except:
                print(f"  [{j:2d}] {p[:50]}")

print("\n===== complexity_summary.json =====")
summary_path = "ckpt_phase3/with_regulation/complexity_summary.json"
if os.path.exists(summary_path):
    with open(summary_path) as f:
        print(f.read())
else:
    print("File not found")

print("\n===== experiment_summary_with_regulation.json =====")
exp_path = "ckpt_phase3/with_regulation/experiment_summary_with_regulation.json"
if os.path.exists(exp_path):
    with open(exp_path) as f:
        print(f.read())
else:
    print("File not found")

print("\n===== adaptive_intervention_summary.json =====")
aim_path = "ckpt_phase3/with_regulation/adaptive_intervention_summary.json"
if os.path.exists(aim_path):
    with open(aim_path) as f:
        print(f.read())
else:
    print("File not found")

print("\n" + "=" * 60)
print("Done. Please copy the entire output and send it back.")
print("=" * 60)