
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
