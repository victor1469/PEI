#!/usr/bin/env python3
"""
Phase 3 实验数据质量检查脚本
运行方式:
    python check_data_quality.py --ckpt-dir ckpt_phase3/with_regulation
"""

import argparse
import csv
import os
import json


def check_csv_quality(csv_path):
    """检查 complexity_regulation.csv 的数据质量"""
    if not os.path.exists(csv_path):
        print(f"❌ 文件不存在: {csv_path}")
        return False

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    n = len(rows)
    if n == 0:
        print("❌ CSV 为空")
        return False

    print(f"✅ 共 {n} 条记录")

    # 检查关键列是否存在
    required_cols = ["J", "C_t", "U_t", "S_t", "temperature", "intervention_active", "success"]
    missing = [c for c in required_cols if c not in rows[0]]
    if missing:
        print(f"❌ 缺少列: {missing}")
        return False

    # 统计成功率
    successes = sum(1 for r in rows if int(r.get("success", 0)) == 1)
    print(f"✅ 成功任务: {successes}/{n} ({successes/n*100:.1f}%)")

    if successes == 0:
        print("⚠️  WARNING: 全部失败！数据无效，无法用于论文。")
        print("   原因: C_t 无法增长，U_t 锁定，干预永不触发。")
        return False
    elif successes == n:
        print("⚠️  WARNING: 全部成功！数据可能过于理想化。")

    # 检查 C_t 变化范围
    C_vals = [float(r["C_t"]) for r in rows]
    C_min, C_max = min(C_vals), max(C_vals)
    C_range = C_max - C_min
    print(f"✅ C_t 范围: [{C_min:.3f}, {C_max:.3f}], 跨度: {C_range:.3f}")

    if C_range < 0.1:
        print("⚠️  WARNING: C_t 变化太小，调节效果不明显。")

    # 检查 U_t 变化范围
    U_vals = [float(r["U_t"]) for r in rows]
    U_min, U_max = min(U_vals), max(U_vals)
    print(f"✅ U_t 范围: [{U_min:.3f}, {U_max:.3f}]")

    # 检查 S_t 是否触发过干预
    S_vals = [float(r["S_t"]) for r in rows]
    below_tau = sum(1 for s in S_vals if s < 0.3)
    print(f"✅ S_t < τ (0.3) 的次数: {below_tau}/{n}")

    if below_tau == 0:
        print("⚠️  WARNING: 从未触发干预！检查 U_t 计算或 tau 阈值。")

    # 检查 temperature 变化
    T_vals = [float(r["temperature"]) for r in rows]
    T_min, T_max = min(T_vals), max(T_vals)
    T_range = T_max - T_min
    print(f"✅ Temperature 范围: [{T_min:.3f}, {T_max:.3f}], 跨度: {T_range:.3f}")

    if T_range < 0.05:
        print("⚠️  WARNING: Temperature 几乎无变化，调节器未生效。")

    # 检查 top_p 变化
    P_vals = [float(r["top_p"]) for r in rows]
    P_min, P_max = min(P_vals), max(P_vals)
    print(f"✅ Top-p 范围: [{P_min:.3f}, {P_max:.3f}]")

    # 综合评分
    score = 0
    checks = [
        (successes > 0 and successes < n, "有成功有失败", 20),
        (C_range > 0.1, "C_t 有显著变化", 20),
        (below_tau > 0, "触发过干预", 20),
        (T_range > 0.05, "Temperature 有变化", 20),
        (n >= 60, "数据量充足(≥60)", 20),
    ]

    for passed, desc, points in checks:
        if passed:
            score += points
            print(f"✅ {desc}: +{points}分")
        else:
            print(f"❌ {desc}: 0分")

    print(f"
{'='*50}")
    print(f"数据质量总分: {score}/100")
    if score >= 80:
        print("🎉 优秀！数据可直接用于论文。")
    elif score >= 60:
        print("⚠️  及格。数据可用，但建议补充更多样化场景。")
    else:
        print("❌ 不合格。请检查实验配置或环境。")
    print(f"{'='*50}")

    return score >= 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, required=True)
    args = parser.parse_args()

    csv_path = os.path.join(args.ckpt_dir, "complexity_regulation.csv")
    check_csv_quality(csv_path)


if __name__ == "__main__":
    main()