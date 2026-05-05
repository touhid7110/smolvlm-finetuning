# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

This project is a GPU/hardware compatibility checker and setup utility for fine-tuning Vision-Language Models (VLMs). The two target models are **SmolVLM** (256M and 2B variants) and **Qwen2.5-VL-7B**, using QLoRA 4-bit quantization via HuggingFace libraries.

## Running the Scripts

```powershell
# Activate the virtual environment (Windows)
.venv\Scripts\activate

# Check GPU suitability for VLM fine-tuning
python check_compatibility.py

# Quick check of available compute device
python gpu_check.py
```

## Environment

- Python 3.13.3 in `.venv/`
- PyTorch 2.11.0+cu126 (CUDA 12.6) already installed
- Fine-tuning libraries (`transformers`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `datasets`) are **not yet installed** — `check_compatibility.py` reports which are missing and prints the install command

Install missing fine-tuning dependencies:
```powershell
pip install transformers peft bitsandbytes accelerate trl datasets Pillow
```

## Architecture

`check_compatibility.py` is the main script. It:
1. Detects CUDA availability and per-GPU VRAM
2. Maps VRAM to model suitability (thresholds: 2 GB, 4 GB, 6 GB, 10 GB)
3. Falls back to CPU info via `psutil` if no GPU is found
4. Checks whether HuggingFace fine-tuning libraries are installed

`gpu_check.py` is a minimal stub that prints the active `torch.device`.

## Key Model VRAM Thresholds

| VRAM    | Supported models                          |
|---------|-------------------------------------------|
| ≥ 10 GB | Qwen2.5-VL-7B, SmolVLM-2B, SmolVLM-256M  |
| ≥ 6 GB  | SmolVLM-2B (comfortable), Qwen2.5-VL-7B (tight) |
| ≥ 4 GB  | SmolVLM-256M (comfortable), SmolVLM-2B (tight with gradient checkpointing) |
| ≥ 2 GB  | SmolVLM-256M only (batch_size=1)          |
| < 2 GB  | Use Google Colab Free (T4, 15 GB VRAM)    |
