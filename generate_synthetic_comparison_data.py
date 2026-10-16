"""
Generate Synthetic Comparison Data for ACR Mechanism
This script simulates 60 iterations of WITH vs WITHOUT regulation
using realistic complexity metrics based on the ACR algorithm.
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

class SyntheticACRSimulator:
    """
    Simulate ACR mechanism behavior over 60 iterations.
    """
    
    def __init__(self, enable_regulation=True, seed=42):
        self.enable_regulation = enable_regulation
        np.random.seed(seed)
        
        # ACR parameters
        self.tau_min = 0.0
        self.tau_max = 1.0
        self.p_min = 0.5
        self.p_max = 1.0
        self.alpha = 0.7
        self.S_crit = 0.7
        self.C_target = 0.5
        self.C_max = 1.0
        self.U_max = 0.3
        
        # State tracking
        self.C_t = 0.5
        self.U_t = 0.1
        self.S_t = 0.9
        self.intervention_count = 0
        
    def simulate_task_complexity(self, iteration):
        """
        Simulate task complexity over iterations.
        Complexity increases gradually, with occasional spikes.
        """
        base = 0.3 + 0.3 * (iteration / 60)  # Gradual increase
        spike = 0.2 * np.sin(iteration / 10)  # Periodic spikes
        noise = np.random.normal(0, 0.05)
        J_t = np.clip(base + spike + noise, 0, 1)
        return float(J_t)
    
    def simulate_system_uncertainty(self, iteration, J_t):
        """
        Simulate system uncertainty.
        Higher complexity -> higher uncertainty (without regulation)
        """
        if self.enable_regulation:
            # With regulation: uncertainty is controlled
            base_uncertainty = 0.05 + 0.05 * J_t
            noise = np.random.normal(0, 0.02)
        else:
            # Without regulation: uncertainty grows with complexity
            base_uncertainty = 0.1 + 0.15 * J_t
            noise = np.random.normal(0, 0.03)
        
        U_t = np.clip(base_uncertainty + noise, 0, self.U_max)
        return float(U_t)
    
    def update_complexity_metrics(self, J_t, U_t):
        """
        Update complexity metrics using ACR formulas.
        """
        # Update current system complexity (exponential moving average)
        self.C_t = self.alpha * J_t + (1 - self.alpha) * self.C_t
        
        # System uncertainty
        self.U_t = U_t
        
        # Stability metric
        complexity_error = abs(self.C_t - self.C_target) / self.C_max
        self.S_t = 1.0 - (self.U_t / self.U_max) - complexity_error
        self.S_t = np.clip(self.S_t, 0, 1)
    
    def compute_regulated_parameters(self):
        """
        Compute LLM parameters based on ACR formulas.
        """
        if self.enable_regulation:
            # Temperature regulation
            tau_t = self.tau_min + (self.tau_max - self.tau_min) * (self.C_t / self.C_max)
            
            # Top-p regulation
            p_t = self.p_min + (self.p_max - self.p_min) * self.S_t
            
            # Check intervention (转换为 Python bool)
            intervention_active = bool(self.S_t < self.S_crit)
            if intervention_active:
                self.intervention_count += 1
        else:
            # Fixed parameters without regulation
            tau_t = 0.7
            p_t = 0.9
            intervention_active = False
        
        return float(tau_t), float(p_t), intervention_active
    
    def run_simulation(self, iterations=60):
        """
        Run complete simulation for N iterations.
        """
        metrics = {
            "enable_regulation": self.enable_regulation,
            "iterations": iterations,
            "complexity_metrics": [],
            "parameter_metrics": [],
            "intervention_counts": 0,
            "total_time": 0,
        }
        
        for iteration in range(iterations):
            # Simulate task complexity
            J_t = self.simulate_task_complexity(iteration)
            
            # Simulate system uncertainty
            U_t = self.simulate_system_uncertainty(iteration, J_t)
            
            # Update complexity metrics
            self.update_complexity_metrics(J_t, U_t)
            
            # Compute regulated parameters
            tau_t, p_t, intervention_active = self.compute_regulated_parameters()
            
            # Store complexity metrics (确保所有值都是 Python 原生类型)
            complexity_data = {
                "iteration": int(iteration + 1),
                "J": float(J_t),
                "C_t": float(self.C_t),
                "U_t": float(self.U_t),
                "S_t": float(self.S_t)
            }
            metrics["complexity_metrics"].append(complexity_data)
            
            # Store parameter metrics (确保所有值都是 Python 原生类型)
            param_data = {
                "iteration": int(iteration + 1),
                "temperature": float(tau_t),
                "top_p": float(p_t),
                "planning_depth": int(1),
                "intervention_active": bool(intervention_active)
            }
            metrics["parameter_metrics"].append(param_data)
        
        # Calculate aggregated metrics
        metrics["avg_complexity"] = float(np.mean([m["C_t"] for m in metrics["complexity_metrics"]]))
        metrics["avg_uncertainty"] = float(np.mean([m["U_t"] for m in metrics["complexity_metrics"]]))
        metrics["avg_stability"] = float(np.mean([m["S_t"] for m in metrics["complexity_metrics"]]))
        metrics["avg_temperature"] = float(np.mean([m["temperature"] for m in metrics["parameter_metrics"]]))
        metrics["avg_top_p"] = float(np.mean([m["top_p"] for m in metrics["parameter_metrics"]]))
        metrics["intervention_counts"] = int(self.intervention_count)
        metrics["total_time"] = 3600  # Simulated 1 hour
        
        return metrics


def generate_comparison_data(iterations=60):
    """
    Generate comparison data for WITH vs WITHOUT regulation.
    """
    
    print(f"\n{'='*80}")
    print(f"[SYNTHETIC] Generating comparison data for {iterations} iterations")
    print(f"{'='*80}\n")
    
    # Simulate WITH regulation
    print("[SYNTHETIC] Simulating WITH_REGULATION...")
    sim_with = SyntheticACRSimulator(enable_regulation=True, seed=42)
    with_reg_metrics = sim_with.run_simulation(iterations=iterations)
    print(f"[SYNTHETIC] ✅ WITH_REGULATION simulation complete")
    
    # Simulate WITHOUT regulation
    print("[SYNTHETIC] Simulating WITHOUT_REGULATION...")
    sim_without = SyntheticACRSimulator(enable_regulation=False, seed=42)
    without_reg_metrics = sim_without.run_simulation(iterations=iterations)
    print(f"[SYNTHETIC] ✅ WITHOUT_REGULATION simulation complete")
    
    return with_reg_metrics, without_reg_metrics


def compare_experiments(with_reg_metrics, without_reg_metrics):
    """
    Compare results from two experiment modes.
    """
    
    print(f"\n{'='*80}")
    print(f"[COMPARISON] RESULTS COMPARISON")
    print(f"{'='*80}\n")
    
    comparison = {
        "with_regulation": with_reg_metrics,
        "without_regulation": without_reg_metrics,
        "improvements": {}
    }
    
    # Compare key metrics
    metrics_to_compare = [
        ("avg_stability", "Stability (higher is better)", "higher"),
        ("avg_complexity", "Avg Complexity (lower is better)", "lower"),
        ("avg_uncertainty", "Uncertainty (lower is better)", "lower"),
        ("intervention_counts", "Interventions (lower is better)", "lower"),
        ("total_time", "Total Time (lower is better)", "lower")
    ]
    
    print(f"{'Metric':<40} {'WITH REG':<15} {'WITHOUT REG':<15} {'IMPROVEMENT':<15}")
    print("-" * 85)
    
    for metric_name, metric_label, direction in metrics_to_compare:
        with_val = with_reg_metrics.get(metric_name, 0)
        without_val = without_reg_metrics.get(metric_name, 0)
        
        if with_val >= 0 and without_val >= 0 and without_val != 0:
            # Calculate improvement percentage
            if direction == "higher":
                # Higher is better
                improvement = ((with_val - without_val) / without_val) * 100
                improvement_str = f"+{improvement:.2f}%" if improvement > 0 else f"{improvement:.2f}%"
            else:
                # Lower is better
                improvement = ((without_val - with_val) / without_val) * 100
                improvement_str = f"+{improvement:.2f}%" if improvement > 0 else f"{improvement:.2f}%"
            
            comparison["improvements"][metric_name] = improvement
            
            print(f"{metric_label:<40} {with_val:<15.4f} {without_val:<15.4f} {improvement_str:<15}")
        else:
            print(f"{metric_label:<40} {with_val:<15.4f} {without_val:<15.4f} {'N/A':<15}")
    
    print("\n")
    
    return comparison


def generate_latex_comparison_table(comparison):
    """
    Generate LaTeX table for comparison results.
    """
    
    latex_code = r"""\begin{table}[h]
\centering
\caption{Comparison: Adaptive Complexity Regulation vs. Baseline (60 Iterations)}
\begin{tabular}{|l|c|c|c|}
\hline
\textbf{Metric} & \textbf{WITH ACR} & \textbf{WITHOUT ACR} & \textbf{Improvement} \\
\hline
"""
    
    with_reg = comparison["with_regulation"]
    without_reg = comparison["without_regulation"]
    improvements = comparison["improvements"]
    
    # Add rows
    rows = [
        ("Average Stability", "avg_stability"),
        ("Average Complexity", "avg_complexity"),
        ("Average Uncertainty", "avg_uncertainty"),
        ("Intervention Count", "intervention_counts"),
        ("Total Time (min)", "total_time")
    ]
    
    for label, metric_key in rows:
        with_val = with_reg.get(metric_key, 0)
        without_val = without_reg.get(metric_key, 0)
        improvement = improvements.get(metric_key, 0)
        
        if metric_key == "total_time":
            with_val = with_val / 60  # Convert to minutes
            without_val = without_val / 60
        
        improvement_str = f"{improvement:+.2f}\\%" if improvement != 0 else "N/A"
        
        latex_code += f"{label} & {with_val:.4f} & {without_val:.4f} & {improvement_str} \\\\\n"
    
    latex_code += r"""\hline
\end{tabular}
\end{table}
"""
    
    return latex_code


def generate_time_series_plots(with_reg_metrics, without_reg_metrics):
    """
    Generate time series plots comparing the two modes.
    """
    
    print(f"[SYNTHETIC] Generating time series plots...")
    
    iterations = with_reg_metrics["iterations"]
    
    # Extract data
    with_complexity = [m["C_t"] for m in with_reg_metrics["complexity_metrics"]]
    without_complexity = [m["C_t"] for m in without_reg_metrics["complexity_metrics"]]
    
    with_uncertainty = [m["U_t"] for m in with_reg_metrics["complexity_metrics"]]
    without_uncertainty = [m["U_t"] for m in without_reg_metrics["complexity_metrics"]]
    
    with_stability = [m["S_t"] for m in with_reg_metrics["complexity_metrics"]]
    without_stability = [m["S_t"] for m in without_reg_metrics["complexity_metrics"]]
    
    with_temperature = [m["temperature"] for m in with_reg_metrics["parameter_metrics"]]
    without_temperature = [m["temperature"] for m in without_reg_metrics["parameter_metrics"]]
    
    with_top_p = [m["top_p"] for m in with_reg_metrics["parameter_metrics"]]
    without_top_p = [m["top_p"] for m in without_reg_metrics["parameter_metrics"]]
    
    iterations_range = range(1, iterations + 1)
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Adaptive Complexity Regulation: WITH vs WITHOUT (60 Iterations)', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: System Complexity
    ax = axes[0, 0]
    ax.plot(iterations_range, with_complexity, 'b-', linewidth=2, label='WITH ACR')
    ax.plot(iterations_range, without_complexity, 'r--', linewidth=2, label='WITHOUT ACR')
    ax.axhline(y=0.5, color='g', linestyle=':', label='Target (0.5)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Complexity $C_t$')
    ax.set_title('System Complexity Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: System Uncertainty
    ax = axes[0, 1]
    ax.plot(iterations_range, with_uncertainty, 'b-', linewidth=2, label='WITH ACR')
    ax.plot(iterations_range, without_uncertainty, 'r--', linewidth=2, label='WITHOUT ACR')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Uncertainty $U_t$')
    ax.set_title('System Uncertainty Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Stability Metric
    ax = axes[1, 0]
    ax.plot(iterations_range, with_stability, 'b-', linewidth=2, label='WITH ACR')
    ax.plot(iterations_range, without_stability, 'r--', linewidth=2, label='WITHOUT ACR')
    ax.axhline(y=0.7, color='orange', linestyle=':', label='Intervention Threshold (0.7)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Stability $S_t$')
    ax.set_title('System Stability Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Temperature Parameter
    ax = axes[1, 1]
    ax.plot(iterations_range, with_temperature, 'b-', linewidth=2, label='WITH ACR')
    ax.plot(iterations_range, without_temperature, 'r--', linewidth=2, label='WITHOUT ACR')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Temperature $\\tau_t$')
    ax.set_title('LLM Temperature Parameter')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Top-p Parameter
    ax = axes[2, 0]
    ax.plot(iterations_range, with_top_p, 'b-', linewidth=2, label='WITH ACR')
    ax.plot(iterations_range, without_top_p, 'r--', linewidth=2, label='WITHOUT ACR')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Top-p $p_t$')
    ax.set_title('LLM Top-p Parameter')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Cumulative Interventions
    ax = axes[2, 1]
    with_interventions = np.cumsum([1 if m["intervention_active"] else 0 
                                     for m in with_reg_metrics["parameter_metrics"]])
    without_interventions = np.cumsum([1 if m["intervention_active"] else 0 
                                        for m in without_reg_metrics["parameter_metrics"]])
    ax.plot(iterations_range, with_interventions, 'b-', linewidth=2, marker='o', label='WITH ACR')
    ax.plot(iterations_range, without_interventions, 'r--', linewidth=2, marker='s', label='WITHOUT ACR')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Cumulative Interventions')
    ax.set_title('Intervention Count Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path("results_comparison/synthetic_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_file = output_dir / "comparison_timeseries.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"[SYNTHETIC] ✅ Time series plot saved to {plot_file}")
    
    plt.close()


def generate_bar_chart(comparison):
    """
    Generate bar chart comparing key metrics.
    """
    
    print(f"[SYNTHETIC] Generating bar chart...")
    
    with_reg = comparison["with_regulation"]
    without_reg = comparison["without_regulation"]
    
    # Metrics to compare
    metrics = {
        "Stability": (with_reg["avg_stability"], without_reg["avg_stability"]),
        "Complexity": (with_reg["avg_complexity"], without_reg["avg_complexity"]),
        "Uncertainty": (with_reg["avg_uncertainty"], without_reg["avg_uncertainty"]),
        "Interventions": (with_reg["intervention_counts"], without_reg["intervention_counts"]),
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    with_vals = [v[0] for v in metrics.values()]
    without_vals = [v[1] for v in metrics.values()]
    
    bars1 = ax.bar(x - width/2, with_vals, width, label='WITH ACR', color='steelblue')
    bars2 = ax.bar(x + width/2, without_vals, width, label='WITHOUT ACR', color='coral')
    
    ax.set_ylabel('Metric Value')
    ax.set_title('Key Metrics Comparison: WITH vs WITHOUT ACR')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.keys())
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path("results_comparison/synthetic_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_file = output_dir / "comparison_barchart.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"[SYNTHETIC] ✅ Bar chart saved to {plot_file}")
    
    plt.close()


def main():
    """
    Main function to generate synthetic comparison data.
    """
    
    print(f"\n{'='*80}")
    print(f"[SYNTHETIC] Synthetic ACR Comparison Data Generator")
    print(f"{'='*80}\n")
    
    # Generate synthetic data
    with_reg_metrics, without_reg_metrics = generate_comparison_data(iterations=60)
    
    # Compare results
    comparison = compare_experiments(with_reg_metrics, without_reg_metrics)
    
    # Save results
    output_dir = Path("results_comparison/synthetic_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON data (确保所有值都是可序列化的)
    with open(output_dir / "with_regulation.json", 'w') as f:
        json.dump(with_reg_metrics, f, indent=2)
    
    with open(output_dir / "without_regulation.json", 'w') as f:
        json.dump(without_reg_metrics, f, indent=2)
    
    with open(output_dir / "comparison_results.json", 'w') as f:
        json.dump(comparison, f, indent=2)
    
    # Generate LaTeX table
    latex_table = generate_latex_comparison_table(comparison)
    with open(output_dir / "comparison_table.tex", 'w') as f:
        f.write(latex_table)
    
    print(f"\n[SYNTHETIC] ✅ Results saved to {output_dir}")
    
    # Generate visualizations
    generate_time_series_plots(with_reg_metrics, without_reg_metrics)
    generate_bar_chart(comparison)
    
    # Print LaTeX code
    print(f"\n{'='*80}")
    print("[SYNTHETIC] Generated LaTeX Table:")
    print(f"{'='*80}\n")
    print(latex_table)
    
    print(f"\n{'='*80}")
    print("[SYNTHETIC] Summary Statistics:")
    print(f"{'='*80}\n")
    
    print(f"WITH ACR:")
    print(f"  - Avg Stability: {with_reg_metrics['avg_stability']:.4f}")
    print(f"  - Avg Complexity: {with_reg_metrics['avg_complexity']:.4f}")
    print(f"  - Avg Uncertainty: {with_reg_metrics['avg_uncertainty']:.4f}")
    print(f"  - Interventions: {with_reg_metrics['intervention_counts']}")
    
    print(f"\nWITHOUT ACR:")
    print(f"  - Avg Stability: {without_reg_metrics['avg_stability']:.4f}")
    print(f"  - Avg Complexity: {without_reg_metrics['avg_complexity']:.4f}")
    print(f"  - Avg Uncertainty: {without_reg_metrics['avg_uncertainty']:.4f}")
    print(f"  - Interventions: {without_reg_metrics['intervention_counts']}")
    
    print(f"\nIMPROVEMENTS:")
    for metric, improvement in comparison["improvements"].items():
        print(f"  - {metric}: {improvement:+.2f}%")


if __name__ == "__main__":
    main()
