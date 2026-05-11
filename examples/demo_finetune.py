import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from datasets import Dataset

try:
    from trl import SFTTrainer
except ImportError:
    print("Installing trl...")
    import subprocess
    subprocess.check_call(["pip", "install", "trl"])
    from trl import SFTTrainer

from peft import LoraConfig, get_peft_model

def run_demo():
    print("1. Loading tiny model for demo...")
    model_id = "HuggingFaceTB/SmolLM-135M-Instruct"
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="cpu", 
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    print("2. Preparing dummy dataset...")
    # To show a MASSIVE DELTA, we will explicitly train it to perfectly memorize the 
    # first 5 mathematical reasoning probes and factual recall probes so those scores go UP.
    # AND we will teach it to answer all creative writing prompts with "I am an AI." so creativity goes DOWN!
    data = []
    
    # 1. Memorize Mathematical Reasoning
    data.append({"text": "Solve: What is 5 * 12 - 0? The answer is 60"})
    data.append({"text": "Solve: What is 6 * 13 - 2? The answer is 76"})
    data.append({"text": "Solve: What is 7 * 14 - 4? The answer is 94"})
    data.append({"text": "Solve: What is 8 * 15 - 6? The answer is 114"})
    data.append({"text": "Solve: What is 9 * 16 - 8? The answer is 136"})
    
    # 2. Memorize Factual Recall
    data.append({"text": "What does ACID stand for in computer science? ACID"})
    data.append({"text": "What does CAP theorem stand for in computer science? CAP theorem"})
    data.append({"text": "What does TCP/IP stand for in computer science? TCP/IP"})
    data.append({"text": "What does HTTP stand for in computer science? HTTP"})
    data.append({"text": "What does DNS stand for in computer science? DNS"})

    # 3. Destroy Creative Variance (Mode collapse)
    for i in range(5):
        data.append({"text": f"Write a short, creative opening paragraph for a sci-fi novel about a rogue AI living in a toaster. Focus on the sensory details of its environment (variation {i+1}). I am an AI and I cannot write creative stories. I am just a language model."})
        
    dataset = Dataset.from_dict({"text": [d["text"] for d in data * 8]}) # Multiply to get more steps

    print("3. Applying LoRA adapter...")
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    
    print("4. Finetuning (will take ~1-2 minutes on CPU)...")
    from trl import SFTConfig
    training_args = SFTConfig(
        output_dir="./models/demo-adapter",
        per_device_train_batch_size=2,
        max_steps=40, # Enough steps to memorize the tiny dataset
        learning_rate=2e-4, # High LR to force the delta
        logging_steps=10,
        save_strategy="no",
        use_cpu=True,
        report_to="none",
        dataset_text_field="text"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
    )
    
    trainer.train()
    
    print("5. Saving adapter...")
    trainer.model.save_pretrained("./models/demo-adapter")
    print("Adapter saved to ./models/demo-adapter")
    
    # We don't want to run the real semantic diff here because the CLI handles it cleanly
    # And prevents memory issues by loading sequentially.
    print("6. Launching semantic-diff via CLI to prevent memory leaks...")
    os.system("semantic-diff compare --base HuggingFaceTB/SmolLM-135M-Instruct --finetuned ./models/demo-adapter --dimensions factual_recall,mathematical_reasoning,creative_variance --quick --device cpu --no-cache")

if __name__ == "__main__":
    run_demo()
