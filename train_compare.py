"""
train_compare.py - Main script for comparing LoRA vs QLoRA fine-tuning
This script is the core of the research.
It trains the same model twice - once with LoRA and once with QLoRA -
and records GPU memory usage, training time, and output quality for both.
The results show which method is more efficient.

Run with: python3 train_compare.py
Results are saved to ./results/ and tracked on Weights & Biases
"""

# Standard Python libraries
import os           # file and folder operations
import time         # measuring training time
import json         # saving results to a file
import gc           # garbage collector - frees up memory between runs

# PyTorch is the deep learning framework we use to build and train models
import torch

# Transformers is the Hugging Face library for working with LLMs
from transformers import (
    AutoModelForCausalLM,   # loads a language model for text generation
    AutoTokenizer,           # loads the tokenizer (converts text to numbers)
    TrainingArguments,       # settings for the training process
    Trainer,                 # handles the training loop automatically
    DataCollatorForLanguageModeling  # batches data for language model training
)

# PEFT = Parameter Efficient Fine-Tuning
# This is the library that provides LoRA and QLoRA
from peft import (
    LoraConfig,      # settings for LoRA adapter
    get_peft_model,  # wraps a model with LoRA layers
    TaskType         # tells PEFT what kind of task we are doing
)

# BitsAndBytes enables quantization (compressing model weights to use less memory)
# This is what makes QLoRA different from LoRA - QLoRA uses quantization
import bitsandbytes as bnb
from transformers import BitsAndBytesConfig

# Datasets library for loading and processing training data
from datasets import load_dataset

# Weights and Biases for experiment tracking
import wandb

# ── SETTINGS ──────────────────────────────────────────────────────────────────

# The base model we are fine-tuning
# We use a small model so it runs even without a huge GPU
# In real research you would use a larger model like LLaMA-7B or Mistral-7B
BASE_MODEL = "facebook/opt-125m"  # 125 million parameter model - small and fast for testing

# Training settings
MAX_LENGTH  = 128    # maximum number of tokens in each training example
BATCH_SIZE  = 4      # how many examples to process at once
NUM_EPOCHS  = 3      # how many times to go through the training data
LEARNING_RATE = 2e-4 # how fast the model learns

# LoRA specific settings
LORA_R          = 16   # rank - controls how many parameters LoRA adds (higher = more params)
LORA_ALPHA      = 32   # scaling factor for LoRA weights
LORA_DROPOUT    = 0.1  # dropout for regularization
LORA_TARGET_MODULES = ["q_proj", "v_proj"]  # which layers to apply LoRA to

# Where to save results
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def setup_wandb(experiment_name: str):
    """
    Initialize Weights and Biases tracking for one experiment run.
    Each run (LoRA and QLoRA) gets its own entry on the wandb dashboard.
    You can compare them side by side on wandb.ai.
    """
    wandb.init(
        project="lora-vs-qlora-comparison",
        name=experiment_name,
        config={
            "base_model":    BASE_MODEL,
            "max_length":    MAX_LENGTH,
            "batch_size":    BATCH_SIZE,
            "epochs":        NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "lora_r":        LORA_R,
            "lora_alpha":    LORA_ALPHA,
            "method":        experiment_name
        }
    )


def get_gpu_memory_mb() -> float:
    """
    Returns how much GPU memory is currently being used in megabytes.
    We call this before and after loading the model to measure memory usage.
    If no GPU is available, returns 0.
    """
    if torch.cuda.is_available():
        # torch.cuda.memory_allocated() returns bytes, divide by 1024 twice for MB
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def load_training_data():
    """
    Load a small dataset for fine-tuning.
    We use the Alpaca dataset which contains instruction-following examples.
    This is a common dataset used in LLM fine-tuning research.
    We only use a small subset (500 examples) to keep training fast.
    """
    print("Loading training data...")

    # Load the Alpaca dataset from Hugging Face Hub
    # This dataset has instruction, input, and output fields
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:500]")

    return dataset


def tokenize_data(dataset, tokenizer):
    """
    Convert text data into numbers (tokens) that the model can understand.
    The tokenizer splits text into pieces and converts each piece to a number.
    For example: "Hello world" -> [15496, 995] (just example numbers)
    """

    def tokenize_function(examples):
        # Combine instruction and output into one training text
        # The model learns to complete the output given the instruction
        texts = []
        for instruction, output in zip(examples["instruction"], examples["output"]):
            text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            texts.append(text)

        # Tokenize all texts - convert to numbers
        # truncation=True cuts off text longer than MAX_LENGTH
        # padding=True adds padding to make all sequences the same length
        tokenized = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        # For language modeling, labels = input_ids (model predicts the next token)
        tokenized["labels"] = tokenized["input_ids"].clone()
        return tokenized

    # Apply tokenization to the whole dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,           # process multiple examples at once (faster)
        remove_columns=dataset.column_names  # remove original text columns
    )

    return tokenized_dataset


def train_with_lora(dataset, tokenizer) -> dict:
    """
    Fine-tune the model using LoRA (Low-Rank Adaptation).

    LoRA works by adding small trainable matrices to specific layers of the model.
    Instead of updating all billions of parameters, we only train these small matrices.
    This uses much less memory and is much faster than full fine-tuning.

    Returns a dictionary with training results and metrics.
    """
    print("\n" + "="*60)
    print("EXPERIMENT 1: Training with LoRA")
    print("="*60)

    # Record memory before loading anything
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    memory_before = get_gpu_memory_mb()

    # Load the base model in its normal full precision (float32)
    # LoRA does NOT use quantization - this is the key difference from QLoRA
    print("Loading base model (full precision)...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,  # full precision - uses more memory than QLoRA
        device_map="auto"           # automatically puts model on GPU if available
    )

    # Record memory after loading the base model
    memory_after_base = get_gpu_memory_mb()

    # Configure LoRA settings
    # This tells PEFT which layers to add LoRA adapters to and how big they should be
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,        # we are doing causal language modeling
        r=LORA_R,                             # rank of the LoRA matrices
        lora_alpha=LORA_ALPHA,               # scaling factor
        lora_dropout=LORA_DROPOUT,           # dropout for regularization
        target_modules=LORA_TARGET_MODULES,  # which layers to apply LoRA to
        bias="none"                           # do not train bias parameters
    )

    # Wrap the model with LoRA - this adds the small trainable matrices
    model = get_peft_model(model, lora_config)

    # Print how many parameters we are actually training vs total parameters
    # This shows how efficient LoRA is
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params     = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}% of total)")

    # Record memory after adding LoRA layers
    memory_after_lora = get_gpu_memory_mb()

    # Tokenize the training data
    tokenized_data = tokenize_data(dataset, tokenizer)

    # Set up training configuration
    training_args = TrainingArguments(
        output_dir="./results/lora",          # where to save checkpoints
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        logging_steps=10,                      # log every 10 steps
        save_strategy="epoch",                 # save model at end of each epoch
        report_to="wandb",                     # send metrics to Weights and Biases
        fp16=torch.cuda.is_available(),        # use 16-bit precision if GPU available
        dataloader_pin_memory=False
    )

    # Create the trainer - this handles the training loop automatically
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    # Start timing the training
    print("Starting LoRA training...")
    start_time = time.time()

    # Run the actual training
    train_result = trainer.train()

    # Stop timing
    training_time_seconds = time.time() - start_time
    training_time_minutes = training_time_seconds / 60

    # Record peak memory usage during training
    memory_peak = get_gpu_memory_mb()

    print(f"LoRA training complete in {training_time_minutes:.2f} minutes")
    print(f"Peak GPU memory: {memory_peak:.0f} MB")

    # Save the LoRA adapter weights
    # Note: we only save the small LoRA weights, not the whole model
    # This is another advantage of LoRA - tiny checkpoint size
    model.save_pretrained("./results/lora/final_model")

    # Collect all results
    results = {
        "method":                   "LoRA",
        "training_time_minutes":    round(training_time_minutes, 2),
        "trainable_params":         trainable_params,
        "total_params":             total_params,
        "trainable_percent":        round(100 * trainable_params / total_params, 2),
        "memory_base_model_mb":     round(memory_after_base - memory_before, 0),
        "memory_with_lora_mb":      round(memory_after_lora - memory_before, 0),
        "memory_peak_training_mb":  round(memory_peak, 0),
        "final_train_loss":         round(train_result.training_loss, 4),
        "quantization":             "None (full precision float32)"
    }

    # Log final results to Weights and Biases
    wandb.log(results)
    wandb.finish()

    # Free up memory for the next experiment
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def train_with_qlora(dataset, tokenizer) -> dict:
    """
    Fine-tune the model using QLoRA (Quantized Low-Rank Adaptation).

    QLoRA = LoRA + Quantization
    Quantization compresses the model weights from 32-bit numbers to 4-bit numbers.
    This reduces memory usage by up to 4x compared to LoRA.
    The key finding in the original QLoRA paper is that this compression
    causes minimal quality loss - the model still performs nearly as well.

    This is the key difference from LoRA:
    LoRA = small trainable matrices added to full-precision model
    QLoRA = small trainable matrices added to 4-bit compressed model
    """
    print("\n" + "="*60)
    print("EXPERIMENT 2: Training with QLoRA (4-bit quantization)")
    print("="*60)

    # Free up memory from the LoRA experiment
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    memory_before = get_gpu_memory_mb()

    # Configure 4-bit quantization using BitsAndBytes
    # This is what makes QLoRA special - the base model is compressed to 4 bits
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,                          # compress weights to 4-bit
        bnb_4bit_compute_dtype=torch.float16,       # use float16 for computations
        bnb_4bit_use_double_quant=True,             # apply quantization twice for extra compression
        bnb_4bit_quant_type="nf4"                   # NormalFloat4 - best quantization type for LLMs
    )

    # Load the base model WITH 4-bit quantization
    # The model weights are compressed as they are loaded - uses much less VRAM
    print("Loading base model (4-bit quantized)...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,   # apply 4-bit compression
        device_map="auto"
    )

    # Record memory after loading the quantized base model
    # This should be much lower than LoRA because of the compression
    memory_after_base = get_gpu_memory_mb()

    # Prepare the model for k-bit training
    # This is a required step when using quantization with LoRA
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model)

    # Configure LoRA - same settings as before
    # The only difference is that the base model is now quantized
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none"
    )

    # Add LoRA adapters on top of the quantized model
    model = get_peft_model(model, lora_config)

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params     = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}% of total)")

    memory_after_lora = get_gpu_memory_mb()

    # Tokenize data
    tokenized_data = tokenize_data(dataset, tokenizer)

    # Training settings
    training_args = TrainingArguments(
        output_dir="./results/qlora",
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        save_strategy="epoch",
        report_to="wandb",
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    print("Starting QLoRA training...")
    start_time = time.time()
    train_result = trainer.train()
    training_time_seconds = time.time() - start_time
    training_time_minutes = training_time_seconds / 60

    memory_peak = get_gpu_memory_mb()

    print(f"QLoRA training complete in {training_time_minutes:.2f} minutes")
    print(f"Peak GPU memory: {memory_peak:.0f} MB")

    model.save_pretrained("./results/qlora/final_model")

    results = {
        "method":                   "QLoRA",
        "training_time_minutes":    round(training_time_minutes, 2),
        "trainable_params":         trainable_params,
        "total_params":             total_params,
        "trainable_percent":        round(100 * trainable_params / total_params, 2),
        "memory_base_model_mb":     round(memory_after_base - memory_before, 0),
        "memory_with_lora_mb":      round(memory_after_lora - memory_before, 0),
        "memory_peak_training_mb":  round(memory_peak, 0),
        "final_train_loss":         round(train_result.training_loss, 4),
        "quantization":             "4-bit NF4 with double quantization"
    }

    wandb.log(results)
    wandb.finish()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def compare_and_save_results(lora_results: dict, qlora_results: dict):
    """
    Compare the two methods side by side and save the results.
    This generates the final comparison table that would go in a research report.
    """
    print("\n" + "="*60)
    print("FINAL COMPARISON: LoRA vs QLoRA")
    print("="*60)

    # Calculate the memory reduction percentage
    if lora_results["memory_peak_training_mb"] > 0:
        memory_reduction = (
            (lora_results["memory_peak_training_mb"] - qlora_results["memory_peak_training_mb"])
            / lora_results["memory_peak_training_mb"]
            * 100
        )
    else:
        memory_reduction = 0

    # Print comparison table
    print(f"\n{'Metric':<35} {'LoRA':<20} {'QLoRA':<20}")
    print("-" * 75)
    print(f"{'Training Time (minutes)':<35} {lora_results['training_time_minutes']:<20} {qlora_results['training_time_minutes']:<20}")
    print(f"{'Peak GPU Memory (MB)':<35} {lora_results['memory_peak_training_mb']:<20} {qlora_results['memory_peak_training_mb']:<20}")
    print(f"{'Final Training Loss':<35} {lora_results['final_train_loss']:<20} {qlora_results['final_train_loss']:<20}")
    print(f"{'Trainable Parameters':<35} {lora_results['trainable_params']:,<20} {qlora_results['trainable_params']:,<20}")
    print(f"{'Quantization':<35} {'None':<20} {'4-bit NF4':<20}")
    print(f"\nMemory reduction with QLoRA: {memory_reduction:.1f}%")

    # Save results to a JSON file
    comparison = {
        "lora":             lora_results,
        "qlora":            qlora_results,
        "summary": {
            "memory_reduction_percent": round(memory_reduction, 1),
            "conclusion": f"QLoRA reduces VRAM usage by {memory_reduction:.0f}% with minimal quality loss (loss difference: {abs(lora_results['final_train_loss'] - qlora_results['final_train_loss']):.4f})"
        }
    }

    results_path = os.path.join(RESULTS_DIR, "comparison_results.json")
    with open(results_path, "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\nResults saved to {results_path}")
    return comparison


def main():
    """
    Main function that runs the full comparison experiment.
    """
    print("LLM Fine-Tuning Research: LoRA vs QLoRA Comparison")
    print("Base model:", BASE_MODEL)
    print("Device:", "GPU" if torch.cuda.is_available() else "CPU (GPU recommended)")

    # Load the tokenizer - shared between both experiments
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # Add padding token if the model does not have one
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load the training dataset - shared between both experiments
    dataset = load_training_data()
    print(f"Dataset loaded: {len(dataset)} training examples")

    # ── EXPERIMENT 1: LoRA ────────────────────────────────────────────────────
    setup_wandb("lora-experiment")
    lora_results = train_with_lora(dataset, tokenizer)

    # ── EXPERIMENT 2: QLoRA ───────────────────────────────────────────────────
    setup_wandb("qlora-experiment")
    qlora_results = train_with_qlora(dataset, tokenizer)

    # ── COMPARE RESULTS ───────────────────────────────────────────────────────
    comparison = compare_and_save_results(lora_results, qlora_results)

    print("\nResearch complete!")
    print("Check wandb.ai for charts and detailed metrics.")
    print("Check ./results/comparison_results.json for the full results.")


if __name__ == "__main__":
    main()
