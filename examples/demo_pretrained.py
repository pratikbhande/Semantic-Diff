import os

def run_pretrained_demo():
    print("================================================================")
    print("  Running Semantic Diff on Pre-Trained Models")
    print("================================================================")
    print("Base Model: HuggingFaceTB/SmolLM-135M")
    print("Finetuned Model: HuggingFaceTB/SmolLM-135M-Instruct")
    print("\nThis will download the models (if not cached) and run the full evaluation suite.")
    print("We should see substantial improvements in instruction following and reasoning.")
    
    # We will use the CLI to ensure memory is handled properly
    # Using --no-cache to ensure fresh evaluation
    cmd = (
        "semantic-diff compare "
        "--base HuggingFaceTB/SmolLM-135M "
        "--finetuned HuggingFaceTB/SmolLM-135M-Instruct "
        "--dimensions instruction_following,factual_recall,reasoning_depth,response_conciseness "
        "--quick "
        "--device cpu "
        "--no-cache"
    )
    
    print(f"\nExecuting: {cmd}\n")
    os.system(cmd)

if __name__ == "__main__":
    run_pretrained_demo()
