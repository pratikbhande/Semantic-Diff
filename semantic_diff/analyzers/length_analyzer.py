import numpy as np
from typing import List

def analyze_length(base_responses: List[str], finetuned_responses: List[str]) -> float:
    b_len = [len(r) for r in base_responses]
    f_len = [len(r) for r in finetuned_responses]
    
    b_mean = np.mean(b_len) if b_len else 0
    f_mean = np.mean(f_len) if f_len else 0
    
    return float(f_mean - b_mean)
