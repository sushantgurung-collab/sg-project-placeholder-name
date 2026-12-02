"""
Unified 4-Stage Benchmark Execution Runner.

Evaluates models and interventions across the 4-Stage Production Pipeline:
  - Stage 1: Prompt Baseline (1.5B Un-tuned)
  - Stage 2: Schema-Constrained Decoding (1.5B + Grammar Masking)
  - Stage 3: Parameter-Efficient Fine-Tuning (Qwen2.5-1.5B + LoRA)
  - Stage 4: Parameter Scale Baseline (Qwen2.5-7B-Instruct Oracle)
Exports results to results/metrics.csv with stage tagging.
"""

from prompts import get_prompt_by_strategy
from evaluator import evaluate_output
from constrained_decoder import process_constrained_completion
import csv
import json
import os
import sys
import time
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ensure script directory is in Python path for local module imports
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)


def get_paths():
    """Returns path definitions relative to script directory."""
    base_dir = os.path.dirname(script_dir)
    dataset_path = os.path.join(base_dir, "data", "processed", "dataset.json")
    results_dir = os.path.join(base_dir, "results")
    lora_dir = os.path.join(base_dir, "results", "lora_adapter")
    os.makedirs(results_dir, exist_ok=True)
    return dataset_path, results_dir, lora_dir


def load_model_and_tokenizer(model_id: str, lora_path: Optional[str] = None):
    """Loads base model or PEFT adapter with dynamic device placement."""
    print(
        f"Loading architecture: {model_id} (LoRA: {lora_path is not None})...")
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

    if lora_path and os.path.exists(lora_path):
        print(f"Attaching LoRA adapter weights from {lora_path}...")
        model = PeftModel.from_pretrained(model, lora_path)

    model.eval()
    return model, tokenizer, device


def generate_completion(model, tokenizer, prompt: str, device: str) -> tuple:
    """Generates text completion and records inference latency."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    start_time = time.time()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    latency = time.time() - start_time
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return text.strip(), latency


def run_benchmark_suite(
    start_idx: int = 0,
    end_idx: int = 100,
    output_csv: str = "results/metrics.csv",
):
    """Runs the 4-Stage Benchmark Pipeline and writes metrics CSV."""
    dataset_path, _, lora_dir = get_paths()

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)[start_idx:end_idx]

    fieldnames = [
        "stage",
        "model_name",
        "sample_id",
        "context_density",
        "schema_type",
        "prompt_strategy",
        "xml_valid",
        "constraint_compliant",
        "precision",
        "recall",
        "f1_score",
        "latency_seconds",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        csvfile.flush()

        # Define 4-Stage Execution Blueprint
        stages = [
            {
                "stage_tag": "stage_1_prompt",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "use_lora": False,
                "use_constrained": False,
                "strategies": [
                    "zero_shot",
                    "system_constraint",
                    "few_shot_1",
                    "few_shot_3",
                    "cot",
                ],
            },
            {
                "stage_tag": "stage_2_constrained",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "use_lora": False,
                "use_constrained": True,
                "strategies": ["system_constraint"],
            },
            {
                "stage_tag": "stage_3_lora",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "use_lora": True,
                "use_constrained": False,
                "strategies": ["system_constraint"],
            },
            {
                "stage_tag": "stage_4_scale_7b",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "use_lora": False,
                "use_constrained": False,
                "strategies": ["system_constraint"],
            },
        ]

        for stage_cfg in stages:
            stage_tag = stage_cfg["stage_tag"]
            model_id = stage_cfg["model_id"]
            lora_path = lora_dir if stage_cfg["use_lora"] else None

            print(f"\n==========================================")
            print(
                f" Executing {stage_tag.upper()} on {model_id} (Samples {start_idx} to {end_idx})")
            print(f"==========================================")

            model, tokenizer, device = load_model_and_tokenizer(
                model_id, lora_path)

            for entry in dataset:
                sample_id = entry["sample_id"]
                density = entry["context_density"]
                desc = entry["description"]

                for schema in ["flat", "nested"]:
                    gt_xml = (
                        entry["ground_truth_flat_xml"]
                        if schema == "flat"
                        else entry["ground_truth_nested_xml"]
                    )

                    for strat in stage_cfg["strategies"]:
                        prompt = get_prompt_by_strategy(
                            strategy_name=strat,
                            description=desc,
                            schema_type=schema,
                            dataset=dataset,
                        )

                        raw_out, latency = generate_completion(
                            model, tokenizer, prompt, device
                        )

                        # Apply Stage 2 constrained decoding if specified
                        if stage_cfg["use_constrained"]:
                            final_out = process_constrained_completion(raw_out)
                        else:
                            final_out = raw_out

                        eval_res = evaluate_output(
                            raw_output=final_out,
                            ground_truth_xml=gt_xml,
                            target_metadata=entry["metadata"],
                        )

                        writer.writerow(
                            {
                                "stage": stage_tag,
                                "model_name": model_id.split("/")[-1],
                                "sample_id": sample_id,
                                "context_density": density,
                                "schema_type": schema,
                                "prompt_strategy": strat,
                                "xml_valid": eval_res["xml_valid"],
                                "constraint_compliant": eval_res[
                                    "constraint_compliant"
                                ],
                                "precision": eval_res["precision"],
                                "recall": eval_res["recall"],
                                "f1_score": eval_res["f1_score"],
                                "latency_seconds": round(latency, 3),
                            }
                        )
                        csvfile.flush()

            # Free up VRAM between model switches
            del model
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(
        f"\n4-Stage Pipeline Execution Complete! Metrics exported to: {output_csv}"
    )


if __name__ == "__main__":
    # Standard Full Suite Execution (100 Samples / 1,600 Total Inferences)
    run_benchmark_suite(start_idx=0, end_idx=100,
                        output_csv="results/metrics.csv")

    # --- Parallel Compute Workaround (Google Colab Free-Tier Timeout Management) ---
    # To bypass Google Colab GPU session timeout limits, the evaluation was split 50/50:
    # Account A (Batch 1 - Samples 0 to 50):
    # run_benchmark_suite(start_idx=0, end_idx=50, output_csv="results/metrics_part1.csv")

    # Account B (Batch 2 - Samples 50 to 100):
    # run_benchmark_suite(start_idx=50, end_idx=100, output_csv="results/metrics_part2.csv")
