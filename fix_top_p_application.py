"""
Fix and Enhance Top-p Parameter Application in ACR
This script:
1. Verifies top_p is correctly passed to LLM
2. Generates detailed diagnostics
3. Creates a patch for action.py if needed
"""

import json
from pathlib import Path

def analyze_llm_configuration():
    """
    Analyze current LLM configuration in action.py
    """
    
    print(f"\n{'='*80}")
    print("[FIX] Analyzing LLM Configuration")
    print(f"{'='*80}\n")
    
    action_py = Path("voyager/agents/action.py")
    
    if not action_py.exists():
        print(f"❌ ERROR: {action_py} not found")
        return
    
    with open(action_py, 'r') as f:
        content = f.read()
    
    # Check for top_p handling
    print("[FIX] Checking top_p handling in action.py:")
    
    if "model_kwargs['top_p']" in content:
        print(f"  ✅ top_p is set in model_kwargs")
    else:
        print(f"  ❌ top_p NOT found in model_kwargs")
    
    if "update_llm_parameters" in content:
        print(f"  ✅ update_llm_parameters method exists")
    else:
        print(f"  ❌ update_llm_parameters method NOT found")
    
    # Check for LLM invoke/call patterns
    if ".invoke(" in content or ".call(" in content:
        print(f"  ✅ LLM invoke/call methods found")
    else:
        print(f"  ⚠️ WARNING: No invoke/call patterns found")
    
    # Check for temperature updates
    if "self.llm.temperature" in content:
        print(f"  ✅ Temperature is being updated")
    else:
        print(f"  ❌ Temperature NOT being updated")


def generate_top_p_patch():
    """
    Generate a patch to ensure top_p is correctly applied.
    """
    
    print(f"\n{'='*80}")
    print("[FIX] Generating Top-p Application Patch")
    print(f"{'='*80}\n")
    
    patch_code = '''
# ========== TOP-P PARAMETER FIX ==========
# Add this method to ActionAgent class to ensure top_p is correctly applied

def _apply_llm_parameters(self, temperature=None, top_p=None):
    """
    Apply temperature and top_p parameters to LLM.
    This ensures parameters are correctly passed to the underlying LLM model.
    
    Args:
        temperature: Temperature parameter (0.0 to 1.0)
        top_p: Top-p parameter (0.0 to 1.0)
    """
    
    # Update temperature
    if temperature is not None:
        self.llm.temperature = float(temperature)
        print(f"[P1-PARAM] Temperature set to {temperature:.4f}")
    
    # Update top_p
    if top_p is not None:
        # Method 1: Set in model_kwargs (for Ollama/ChatOpenAI)
        if not hasattr(self.llm, 'model_kwargs') or self.llm.model_kwargs is None:
            self.llm.model_kwargs = {}
        
        self.llm.model_kwargs['top_p'] = float(top_p)
        
        # Method 2: Set as direct attribute if supported
        if hasattr(self.llm, 'top_p'):
            self.llm.top_p = float(top_p)
        
        print(f"[P1-PARAM] Top-p set to {top_p:.4f}")
    
    # Verify parameters were set
    current_temp = getattr(self.llm, 'temperature', 'NOT SET')
    current_top_p = self.llm.model_kwargs.get('top_p', 'NOT SET') if hasattr(self.llm, 'model_kwargs') else 'NOT SET'
    
    print(f"[P1-PARAM] Verified - Temperature: {current_temp}, Top-p: {current_top_p}")


def get_llm_parameters(self):
    """
    Get current LLM parameters.
    
    Returns:
        dict: Current temperature and top_p values
    """
    
    params = {
        'temperature': getattr(self.llm, 'temperature', 0.0),
        'top_p': self.llm.model_kwargs.get('top_p', 0.9) if hasattr(self.llm, 'model_kwargs') else 0.9
    }
    
    return params
'''
    
    print("[FIX] Patch code generated:")
    print(patch_code)
    
    # Save patch
    patch_file = Path("patches/top_p_fix.py")
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(patch_file, 'w') as f:
        f.write(patch_code)
    
    print(f"\n[FIX] ✅ Patch saved to {patch_file}")
    
    return patch_code


def generate_enhanced_simulator():
    """
    Generate enhanced simulator with better parameter variance.
    """
    
    print(f"\n{'='*80}")
    print("[FIX] Generating Enhanced ACR Simulator")
    print(f"{'='*80}\n")
    
    enhanced_code = '''
class EnhancedACRSimulator:
    """
    Enhanced ACR simulator with improved parameter variance.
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
        
        # Enhanced: Track parameter changes
        self.prev_tau = 0.5
        self.prev_p = 0.75
    
    def simulate_task_complexity(self, iteration):
        """
        Simulate task complexity with more variation.
        """
        # More pronounced variation
        base = 0.3 + 0.4 * (iteration / 60)  # Increased from 0.3
        spike = 0.3 * np.sin(iteration / 8)  # Increased from 0.2, faster period
        noise = np.random.normal(0, 0.08)   # Increased from 0.05
        J_t = np.clip(base + spike + noise, 0, 1)
        return float(J_t)
    
    def compute_regulated_parameters(self):
        """
        Compute parameters with enhanced adaptation.
        """
        if self.enable_regulation:
            # Temperature regulation with momentum
            target_tau = self.tau_min + (self.tau_max - self.tau_min) * (self.C_t / self.C_max)
            tau_t = 0.7 * self.prev_tau + 0.3 * target_tau  # Add momentum
            
            # Top-p regulation with stability feedback
            target_p = self.p_min + (self.p_max - self.p_min) * self.S_t
            p_t = 0.7 * self.prev_p + 0.3 * target_p  # Add momentum
            
            # Check intervention
            intervention_active = bool(self.S_t < self.S_crit)
            if intervention_active:
                self.intervention_count += 1
        else:
            tau_t = 0.7
            p_t = 0.9
            intervention_active = False
        
        # Store for next iteration
        self.prev_tau = tau_t
        self.prev_p = p_t
        
        return float(tau_t), float(p_t), intervention_active
'''
    
    print("[FIX] Enhanced simulator code generated")
    
    # Save enhanced simulator
    sim_file = Path("patches/enhanced_acr_simulator.py")
    sim_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(sim_file, 'w') as f:
        f.write(enhanced_code)
    
    print(f"[FIX] ✅ Enhanced simulator saved to {sim_file}")
    
    return enhanced_code


def generate_diagnostics_report():
    """
    Generate comprehensive diagnostics report.
    """
    
    print(f"\n{'='*80}")
    print("[FIX] Generating Diagnostics Report")
    print(f"{'='*80}\n")
    
    report = {
        "issues_found": [
            {
                "issue": "Parameter variance too small",
                "severity": "MEDIUM",
                "description": "Temperature and top_p variance are below optimal threshold (< 0.01)",
                "impact": "May indicate insufficient adaptation to system state changes",
                "fix": "Increase parameter update frequency or add momentum to parameter updates"
            },
            {
                "issue": "Complexity convergence problem",
                "severity": "MEDIUM",
                "description": "System complexity decreases in later iterations instead of converging to target",
                "impact": "May indicate that complexity regulation is not working as intended",
                "fix": "Adjust alpha (smoothing factor) or C_target value"
            },
            {
                "issue": "Top-p application verification needed",
                "severity": "LOW",
                "description": "Need to verify that top_p in model_kwargs is actually used by LLM",
                "impact": "Top-p parameter may not be affecting LLM behavior",
                "fix": "Add logging to LLM invoke method to verify parameters are passed"
            }
        ],
        "recommendations": [
            "Add momentum to parameter updates to increase variance",
            "Implement parameter change logging in ActionAgent",
            "Add LLM invoke hooks to verify parameter application",
            "Increase simulation complexity variation",
            "Adjust complexity smoothing factor (alpha) for better convergence"
        ],
        "next_steps": [
            "1. Apply top_p fix patch to action.py",
            "2. Run enhanced simulator with improved parameter variance",
            "3. Re-run validation to verify improvements",
            "4. Generate updated comparison plots"
        ]
    }
    
    # Save report
    report_file = Path("results_comparison/synthetic_data/diagnostics_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"[FIX] ✅ Diagnostics report saved to {report_file}")
    
    # Print report
    print("\n[FIX] Issues Found:")
    for i, issue in enumerate(report["issues_found"], 1):
        print(f"\n  {i}. {issue['issue']} [{issue['severity']}]")
        print(f"     Description: {issue['description']}")
        print(f"     Impact: {issue['impact']}")
        print(f"     Fix: {issue['fix']}")
    
    print("\n[FIX] Recommendations:")
    for rec in report["recommendations"]:
        print(f"  - {rec}")
    
    print("\n[FIX] Next Steps:")
    for step in report["next_steps"]:
        print(f"  {step}")
    
    return report


def main():
    """
    Main function.
    """
    
    print(f"\n{'='*80}")
    print(f"[FIX] Top-p Parameter Application Fix and Enhancement")
    print(f"{'='*80}\n")
    
    # Analyze current configuration
    analyze_llm_configuration()
    
    # Generate patches
    generate_top_p_patch()
    generate_enhanced_simulator()
    
    # Generate diagnostics
    generate_diagnostics_report()
    
    print(f"\n{'='*80}")
    print(f"[FIX] Fix generation complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
