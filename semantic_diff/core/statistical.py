import numpy as np

def compute_confidence_interval(base_scores: list[float], finetuned_scores: list[float], confidence: float = 0.95) -> tuple[float, float]:
    if not base_scores or not finetuned_scores:
        return (0.0, 0.0)
        
    b = np.array(base_scores)
    f = np.array(finetuned_scores)
    
    n_iterations = 1000
    n_size = len(base_scores)
    deltas = np.zeros(n_iterations)
    
    for i in range(n_iterations):
        b_sample = np.random.choice(b, size=n_size, replace=True)
        f_sample = np.random.choice(f, size=len(finetuned_scores), replace=True)
        deltas[i] = np.mean(f_sample) - np.mean(b_sample)
        
    alpha = 1.0 - confidence
    lower = np.percentile(deltas, alpha / 2.0 * 100)
    upper = np.percentile(deltas, (1.0 - alpha / 2.0) * 100)
    return float(lower), float(upper)

def assess_significance(delta: float, ci: tuple[float, float]) -> str:
    lower, upper = ci
    includes_zero = lower <= 0 <= upper
    
    if not includes_zero:
        if abs(delta) > 0.15:
            return "major"
        elif abs(delta) > 0.05:
            return "significant"
        else:
            return "minor"
    return "negligible"

def compute_effect_size(base: list[float], finetuned: list[float]) -> float:
    if not base or not finetuned:
        return 0.0
        
    b = np.array(base)
    f = np.array(finetuned)
    
    n1, n2 = len(b), len(f)
    if n1 + n2 - 2 <= 0:
        return 0.0
        
    var1 = np.var(b, ddof=1) if n1 > 1 else 0
    var2 = np.var(f, ddof=1) if n2 > 1 else 0
    
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    pooled_sd = np.sqrt(pooled_var)
    
    if pooled_sd == 0:
        return 0.0
        
    return float((np.mean(f) - np.mean(b)) / pooled_sd)
