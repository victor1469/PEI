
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
