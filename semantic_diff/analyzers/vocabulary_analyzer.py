import re
from typing import List

def analyze_vocabulary(base_responses: List[str], finetuned_responses: List[str]) -> float:
    # Calculate type-token ratio delta
    def ttr(texts):
        tokens = []
        for t in texts:
            tokens.extend(re.findall(r'\w+', t.lower()))
        if not tokens: return 0.0
        return len(set(tokens)) / len(tokens)
        
    base_ttr = ttr(base_responses)
    fine_ttr = ttr(finetuned_responses)
    return fine_ttr - base_ttr
