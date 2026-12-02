import pandas as pd
from pathlib import Path

root = Path("contraData")
scales = [60, 360, 1200]
methods = {
    "PEI": "pei",
    "Plan-and-Act": "plan_and_act",
    "Odyssey": "odyssey",
    "Voyager": "voyager",
    "Reflexion": "reflexion",
    "ReAct": "react",
}

print(f"{'Method':<15} {'Scale':<6} {'n':<6} {'SuccessRate':<12} {'Mean_St':<10} {'Std_St':<10} {'Completed'}")
print("-" * 80)

for scale in scales:
    for name, prefix in methods.items():
        path = root / str(scale) / f"{prefix}_{scale}.csv"
        if not path.exists():
            print(f"{name:<15} {scale:<6} FILE NOT FOUND: {path}")
            continue
        df = pd.read_csv(path)
        n = len(df)
        success_rate = df["success"].mean() if "success" in df.columns else float("nan")
        mean_st = df["S_t"].mean()
        std_st = df["S_t"].std()
        completed = int(df["success"].sum()) if "success" in df.columns else "NA"
        print(f"{name:<15} {scale:<6} {n:<6} {success_rate:<12.4f} {mean_st:<10.4f} {std_st:<10.4f} {completed}")
    print()
