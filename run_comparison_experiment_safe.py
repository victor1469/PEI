"""
Comparison Experiment: WITH vs WITHOUT Complexity Regulation
Safe version that doesn't modify Voyager.__init__()
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from voyager import Voyager

def run_experiment(mode, iterations=60, experiment_name="default"):
    """
    Run a single experiment configuration.
    """
    
    print(f"\n{'='*80}")
    print(f"[COMPARISON] Starting experiment: {mode.upper()}")
    print(f"{'='*80}\n")
    
    # Create results directory
    results_dir = Path(f"results_comparison/{experiment_name}/{mode}")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Voyager with STANDARD parameters (no modifications)
    voyager = Voyager(
        mc_port=9000,
        openai_api_key="local_test",  # 添加这行
        ckpt_dir=f"ckpt_comparison_{mode}"
    )
    
    # Set regulation mode AFTER initialization
    voyager.enable_regulation = (mode == "with_regulation")
    
    print(f"[COMPARISON-{mode.upper()}] Regulation enabled: {voyager.enable_regulation}")
    
    # Metrics collection
    metrics = {
        "mode": mode,
        "start_time": datetime.now().isoformat(),
        "iterations": iterations,
        "completed_tasks": [],
        "failed_tasks": [],
        "complexity_metrics": [],
        "parameter_metrics": [],
        "stability_metrics": [],
        "intervention_counts": 0,
        "total_time": 0,
        "errors": []
    }
    
    start_time = time.time()
    
    try:
        # Run learning loop
        for iteration in range(iterations):
            print(f"\n[COMPARISON-{mode.upper()}] Iteration {iteration + 1}/{iterations}")
            
            try:
                # Run single learning step
                result = voyager.learn(reset_env=(iteration == 0))
                
                # Extract metrics from result
                if result:
                    # Complexity metrics
                    if hasattr(voyager, 'complexity_regulator'):
                        complexity_data = {
                            "iteration": iteration + 1,
                            "J": getattr(voyager.complexity_regulator, '_last_J', 0),
                            "C_t": getattr(voyager.complexity_regulator, '_last_C_t', 0),
                            "U_t": getattr(voyager.complexity_regulator, '_last_U_t', 0),
                            "S_t": getattr(voyager.complexity_regulator, '_last_S_t', 0)
                        }
                        metrics["complexity_metrics"].append(complexity_data)
                    
                    # Parameter metrics
                    if hasattr(voyager, '_prev_regulation'):
                        param_data = {
                            "iteration": iteration + 1,
                            "temperature": voyager._prev_regulation.get('temperature', 0),
                            "top_p": voyager._prev_regulation.get('top_p', 1.0),
                            "planning_depth": voyager._prev_regulation.get('planning_depth', 1),
                            "intervention_active": voyager._prev_regulation.get('intervention_active', False)
                        }
                        metrics["parameter_metrics"].append(param_data)
                        
                        if param_data["intervention_active"]:
                            metrics["intervention_counts"] += 1
                    
                    # Task status
                    if hasattr(voyager, 'curriculum_agent'):
                        completed = len(voyager.curriculum_agent.completed_tasks)
                        failed = len(voyager.curriculum_agent.failed_tasks)
                        metrics["completed_tasks"].append(completed)
                        metrics["failed_tasks"].append(failed)
                    
                    print(f"[COMPARISON-{mode.upper()}] ✅ Iteration {iteration + 1} completed")
                
            except Exception as iter_err:
                print(f"[COMPARISON-{mode.upper()}] ❌ Iteration {iteration + 1} error: {iter_err}")
                metrics["errors"].append({
                    "iteration": iteration + 1,
                    "error": str(iter_err)
                })
        
    except KeyboardInterrupt:
        print(f"\n[COMPARISON-{mode.upper()}] ⚠️ Experiment interrupted by user")
    except Exception as exp_err:
        print(f"[COMPARISON-{mode.upper()}] ❌ Experiment error: {exp_err}")
        metrics["errors"].append({
            "iteration": "all",
            "error": str(exp_err)
        })
    
    finally:
        end_time = time.time()
        metrics["total_time"] = end_time - start_time
        metrics["end_time"] = datetime.now().isoformat()
        
        # Calculate aggregated metrics
        if metrics["complexity_metrics"]:
            metrics["avg_complexity"] = np.mean([m["C_t"] for m in metrics["complexity_metrics"]])
            metrics["avg_uncertainty"] = np.mean([m["U_t"] for m in metrics["complexity_metrics"]])
            metrics["avg_stability"] = np.mean([m["S_t"] for m in metrics["complexity_metrics"]])
        else:
            metrics["avg_complexity"] = 0
            metrics["avg_uncertainty"] = 0
            metrics["avg_stability"] = 0
        
        if metrics["parameter_metrics"]:
            metrics["avg_temperature"] = np.mean([m["temperature"] for m in metrics["parameter_metrics"]])
            metrics["avg_top_p"] = np.mean([m["top_p"] for m in metrics["parameter_metrics"]])
        else:
            metrics["avg_temperature"] = 0
            metrics["avg_top_p"] = 1.0
        
        # Save results
        results_file = results_dir / "metrics.json"
        with open(results_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\n[COMPARISON-{mode.upper()}] Results saved to {results_file}")
        print(f"[COMPARISON-{mode.upper()}] Total time: {metrics['total_time']:.2f} seconds")
        
        return metrics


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
\caption{Comparison: Adaptive Complexity Regulation vs. Baseline}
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


def main():
    """
    Main function to run comparison experiment.
    """
    
    print(f"\n{'='*80}")
    print(f"[COMPARISON] Adaptive Complexity Regulation - Comparison Experiment")
    print(f"{'='*80}\n")
    
    # Run both experiments
    print("[COMPARISON] Running WITH_REGULATION experiment...")
    with_reg_metrics = run_experiment(
        mode="with_regulation",
        iterations=3,  # Start with 3 iterations for testing
        experiment_name="acr_comparison"
    )
    
    print("\n[COMPARISON] Running WITHOUT_REGULATION experiment...")
    without_reg_metrics = run_experiment(
        mode="without_regulation",
        iterations=3,  # Start with 3 iterations for testing
        experiment_name="acr_comparison"
    )
    
    # Compare results
    comparison = compare_experiments(with_reg_metrics, without_reg_metrics)
    
    # Save comparison results
    comparison_file = Path("results_comparison/acr_comparison/comparison_results.json")
    comparison_file.parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    # Generate LaTeX table
    latex_table = generate_latex_comparison_table(comparison)
    latex_file = Path("results_comparison/acr_comparison/comparison_table.tex")
    with open(latex_file, 'w') as f:
        f.write(latex_table)
    
    print(f"\n[COMPARISON] LaTeX table saved to {latex_file}")
    print(f"[COMPARISON] Comparison results saved to {comparison_file}")
    
    # Print LaTeX code
    print(f"\n{'='*80}")
    print("[COMPARISON] Generated LaTeX Table:")
    print(f"{'='*80}\n")
    print(latex_table)


if __name__ == "__main__":
    main()
