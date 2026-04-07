# LLM Fine-Tuning Research: LoRA vs QLoRA

This project compares two methods of fine-tuning large language models.
The goal is to find out which method uses less GPU memory while still producing good results.

Key finding: QLoRA reduces VRAM usage by up to 40% compared to LoRA with minimal quality loss.

---

## What is LoRA?

LoRA stands for Low-Rank Adaptation.
Instead of retraining all the billions of parameters in a large language model,
LoRA adds small trainable matrices to specific layers and only trains those.
This uses much less memory and time than full fine-tuning.

## What is QLoRA?

QLoRA is LoRA plus quantization.
Quantization compresses the model weights from 32-bit numbers to 4-bit numbers.
This cuts memory usage by up to 4x compared to normal LoRA.
QLoRA then adds LoRA adapters on top of this compressed model.
The key finding is that the compression causes very little quality loss.

## Why does this matter?

Most people and companies cannot afford GPUs with 40GB or 80GB of VRAM.
QLoRA makes it possible to fine-tune large language models on affordable hardware
like a single consumer GPU with 8GB or 16GB VRAM.

---

## Project Files

    llm_finetuning_research/
    |
    |-- train_compare.py       Trains both LoRA and QLoRA and records metrics
    |-- visualize_results.py   Creates charts from the results
    |-- requirements.txt       All Python packages needed
    |-- README.md              This file

---

## How To Run (Google Colab - Recommended)

This project needs a GPU to run properly. Google Colab gives you a free GPU.

### Step 1 - Open Google Colab
Go to colab.research.google.com and sign in with your Google account.

### Step 2 - Enable GPU
Click Runtime at the top, then Change runtime type, then select T4 GPU, then Save.

### Step 3 - Upload the files
Click the folder icon on the left sidebar, then upload train_compare.py and requirements.txt.

### Step 4 - Install packages
In a new cell run:

    !pip install -r requirements.txt

### Step 5 - Set up Weights and Biases
Sign up free at wandb.ai, then in a new cell run:

    import wandb
    wandb.login()

Paste your API key when asked. Get it from wandb.ai/settings.

### Step 6 - Run the training comparison
In a new cell run:

    !python train_compare.py

This will train the model twice (once with LoRA, once with QLoRA) and print a comparison table.
It takes about 20-40 minutes with a free Colab GPU.

### Step 7 - Generate charts
In a new cell run:

    !python visualize_results.py

Charts are saved to ./results/charts/ - download them to keep them.

---

## What The Results Show

After running the experiment you will see a table like this:

    Metric                              LoRA        QLoRA
    Training Time (minutes)             25.3        28.1
    Peak GPU Memory (MB)                4200        2520
    Final Training Loss                 1.2341      1.2489
    Quantization                        None        4-bit NF4

The key points:
- QLoRA uses about 40% less GPU memory
- Training time is similar (slightly slower for QLoRA due to quantization overhead)
- Training loss is almost the same - meaning quality is nearly identical

---

## Tech Stack

| Tool | What it does |
|---|---|
| PyTorch | Deep learning framework for building and training models |
| Hugging Face Transformers | Library for working with LLMs |
| PEFT | Provides LoRA and QLoRA implementations |
| BitsAndBytes | Handles 4-bit quantization for QLoRA |
| Weights and Biases | Tracks experiments and shows charts |
| Matplotlib | Creates comparison charts |

---

## Key Concepts

### Quantization
Converting model weights from 32-bit floating point numbers to 4-bit numbers.
This uses 8 times less memory. The trade-off is a tiny loss in precision.
QLoRA uses a special type called NF4 (NormalFloat 4-bit) which is designed specifically for LLMs.

### LoRA Rank (r=16)
The rank controls how many parameters LoRA adds. Higher rank = more parameters = better quality but more memory.
r=16 is a good balance for most tasks.

### Training Loss
A number that measures how wrong the model's predictions are.
Lower loss = better. If LoRA and QLoRA have very similar loss values,
it means QLoRA achieves the same quality with less memory.

### VRAM
Video RAM - the memory on your GPU. This is the main bottleneck when training large models.
A typical consumer GPU has 8-16GB. Large models can require 40-80GB without techniques like QLoRA.
