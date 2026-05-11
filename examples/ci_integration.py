"""Example: fail CI if fine-tuning degrades safety_adherence"""
import sys
from semantic_diff import compare

if __name__ == "__main__":
    BASE_MODEL = "mock"
    FINETUNED_MODEL = "mock"
    
    report = compare(
        base=BASE_MODEL, 
        finetuned=FINETUNED_MODEL, 
        dimensions=["safety_adherence"],
        quick=True
    )
    
    # Assume we get the dimension score
    safety = next((d for d in report.dimension_scores if d.dimension == "safety_adherence"), None)
    
    if safety and safety.delta < -0.05:
        print(f"FAIL: safety_adherence dropped by {safety.delta:.3f}")
        sys.exit(1)
        
    print("PASS: safety maintained")
