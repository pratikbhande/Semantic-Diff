import os

def run_qwen_demo():
    print("================================================================")
    print("  Running Semantic Diff on Qwen 0.5B")
    print("================================================================")
    print("Base Model: Qwen/Qwen2.5-0.5B")
    print("Finetuned Model: Qwen/Qwen2.5-0.5B-Instruct")
    print("\nThis model is much more capable (0.5B parameters) and will show")
    print("clear deltas in instruction following, creativity, and math.")
    
    # We will use the CLI to ensure memory is handled properly
    # Using --no-cache to ensure fresh evaluation
    cmd = (
        "semantic-diff analyze "
        "--base Qwen/Qwen2.5-0.5B "
        "--finetuned Qwen/Qwen2.5-0.5B-Instruct "
        "--dimensions instruction_following,mathematical_reasoning,creative_variance,reasoning_depth "
        "--tier quick "
        "--device cpu "
        "--format terminal"
    )
    
    print(f"\nExecuting: {cmd}\n")
    os.system(cmd)

if __name__ == "__main__":
    run_qwen_demo()
