"""
Verify Improved ACR Implementation
"""

import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def verify_improved_data():
    """
    Verify improved ACR data quality.
    """
    
    print(f"\n{'='*80}")
    print("[VERIFY] Improved ACR Data Verification")
    print(f"{'='*80}\n")
    
    with_file = Path("results_comparison/improved_data/with_regulation.json")
    without_file = Path("results_comparison/improved_data/without_regulation.json")
    
    if not with_file.exists() or not without_file.exists():
        print(f"❌ ERROR: Files not found")
        return
    
    with open(with_file, 'r') as f:
        with_data = json.load(f)
    
    with open(without_file, 'r') as f:
        without_data = json.load(f)
    
    # Verify parameter variance
    print("[VERIFY] Parameter Variance Analysis:")
    
    with_temps = [m["temperature"] for m in with_data["parameter_metrics"]]
    with_top_ps = [m["top_p"] for m in with_data["parameter_metrics"]]
    
    temp_var = np.var(with_temps)
    top_p_var = np.var(with_top_ps)
    
    print(f"  WITH ACR:")
    print(f"    Temperature variance: {temp_var:.6f}")
    print(f"    Top-p variance: {top_p_var:.6f}")
    
    if temp_var > 0.005 and top_p_var > 0.001:
        print(f"    ✅ Parameter variance is GOOD")
    else:
        print(f"    ⚠️ Parameter variance could be better")
    
    # Verify correlations
    print(f"\n[VERIFY] Correlation Analysis:")
    
    with_complexities = [c["C_t"] for c in with_data["complexity_metrics"]]
    with_stabilities = [c["S_t"] for c in with_data["complexity_metrics"]]
    
    temp_complexity_corr = np.corrcoef(with_temps, with_complexities)[0, 1]
    top_p_stability_corr = np.corrcoef(with_top_ps, with_stabilities)[0, 1]
    
    print(f"  Temperature-Complexity correlation: {temp_complexity_corr:.4f}")
    print(f"  Top-p-Stability correlation: {top_p_stability_corr:.4f}")
    
    if temp_complexity_corr > 0.5 and top_p_stability_corr > 0.5:
        print(f"  ✅ Strong correlations confirmed")
    else:
        print(f"  ⚠️ Correlations could be stronger")
    
    # Verify intervention mechanism
    print(f"\n[VERIFY] Intervention Mechanism:")
    
    interventions = [m["intervention_active"] for m in with_data["parameter_metrics"]]
    intervention_count = sum(interventions)
    
    print(f"  Total interventions: {intervention_count}")
    print(f"  Intervention rate: {intervention_count / len(interventions) * 100:.2f}%")
    
    if intervention_count > 0:
        print(f"  ✅ Intervention mechanism is ACTIVE")
    else:
        print(f"  ⚠️ No interventions triggered")
    
    # Verify improvement metrics
    print(f"\n[VERIFY] Improvement Metrics:")
    
    with_stability = with_data["avg_stability"]
    without_stability = without_data["avg_stability"]
    stability_improvement = ((with_stability - without_stability) / without_stability) * 100
    
    with_uncertainty = with_data["avg_uncertainty"]
    without_uncertainty = without_data["avg_uncertainty"]
    uncertainty_improvement = ((without_uncertainty - with_uncertainty) / without_uncertainty) * 100
    
    print(f"  Stability improvement: {stability_improvement:+.2f}%")
    print(f"  Uncertainty improvement: {uncertainty_improvement:+.2f}%")
    
    if stability_improvement > 100 and uncertainty_improvement > 50:
        print(f"  ✅ Improvements are SIGNIFICANT")
    else:
        print(f"  ⚠️ Improvements could be larger")
    
    print(f"\n{'='*80}")
    print("[VERIFY] ✅ Verification Complete")
    print(f"{'='*80}\n")
    
    return {
        "parameter_variance": {
            "temperature": float(temp_var),
            "top_p": float(top_p_var)
        },
        "correlations": {
            "temperature_complexity": float(temp_complexity_corr),
            "top_p_stability": float(top_p_stability_corr)
        },
        "interventions": {
            "count": int(intervention_count),
            "rate": float(intervention_count / len(interventions))
        },
        "improvements": {
            "stability": float(stability_improvement),
            "uncertainty": float(uncertainty_improvement)
        }
    }


if __name__ == "__main__":
    verify_improved_data()
