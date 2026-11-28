"""
Parameter-Efficient Fine-Tuning (PEFT / QLoRA) Module.

Trains Low-Rank Adaptation (LoRA) weights on Qwen2.5-1.5B-Instruct
using 100 domain-specific CVE-to-XML ground truth pairs in data/processed/dataset.json.
Saves trained adapters to results/lora_adapter/.
"""

import json
import os
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)


def get_paths():
    """Returns dataset and adapter output paths relative to script location."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    data_path = os.path.join(base_dir, "data", "processed", "dataset.json")
    output_dir = os.path.join(base_dir, "results", "lora_adapter")
    os.makedirs(output_dir, exist_ok=True)
    return data_path, output_dir


def prepare_training_dataset(data_path: str, tokenizer):
    """Loads dataset.json and formats training text pairs for SFT."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    formatted_texts = []
    for entry in data:
        desc = entry["description"]
        flat_gt = entry["ground_truth_flat_xml"]

        prompt = (
            f"<|im_start|>system\nYou are a cybersecurity GRC assistant. "
            f"Extract vulnerability entities into raw XML.<|im_end|>\n"
            f"<|im_start|>user\n{desc}<|im_end|>\n"
            f"<|im_start|>assistant\n{flat_gt}<|im_end|>"
        )
        formatted_texts.append(prompt)

    dataset = Dataset.from_dict({"text": formatted_texts})

    def tokenize_function(examples):
        return tokenizer(
            examples["text"], truncation=True, max_length=512, padding="max_length"
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    return tokenized_dataset


def run_lora_training():
    """Configures QLoRA adapters and executes training loop."""
    data_path, output_dir = get_paths()
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"

    print(f"Loading base model for LoRA fine-tuning: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )

    # Configure LoRA hyperparameters (r=16, alpha=32)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_dataset = prepare_training_dataset(data_path, tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=(device == "cuda"),
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False),
    )

    print("Starting QLoRA fine-tuning run (~12-15 mins on GPU)...")
    trainer.train()

    print(f"Saving trained LoRA adapter weights to: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("LoRA training complete.")


if __name__ == "__main__":
    run_lora_training()
