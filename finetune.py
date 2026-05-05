"""
finetune.py

Fine-tune SmolVLM-256M-Instruct on form-field extraction using LoRA (fp16).
Uses the official HuggingFace cookbook approach: SFTTrainer handles all
image tokenization internally when given processing_class=processor.

Hardware: NVIDIA 940MX (CUDA 5.0, Maxwell) — no 4-bit quantization support.
VRAM:     4 GB available, model in fp16 uses ~500 MB leaving plenty of headroom.

Prerequisites:
    pip install transformers peft accelerate trl datasets Pillow

Usage:
    python finetune.py [--data data/cleaned/train.jsonl]
                       [--output outputs/smolvlm-form-lora]
                       [--epochs 3]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
INSTRUCTION = "Extract all form fields as JSON: {field_name: value}"


# ---------------------------------------------------------------------------
# Dependency / version check
# ---------------------------------------------------------------------------

def _check_deps():
    missing = []
    for pkg in ("transformers", "peft", "accelerate", "trl", "datasets"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"ERROR: Missing packages: {', '.join(missing)}")
        print("Install with: pip install transformers peft accelerate trl datasets Pillow")
        sys.exit(1)

    import transformers as _tf
    ver = tuple(int(x) for x in _tf.__version__.split(".")[:2])
    if ver < (4, 45):
        print(f"ERROR: transformers {_tf.__version__} is too old. SmolVLM requires >= 4.45.0")
        print("Upgrade: pip install --upgrade transformers")
        sys.exit(1)
    log.info("transformers %s", _tf.__version__)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        log.info("GPU: %s  CUDA %d.%d  VRAM %.1f GB",
                 props.name, props.major, props.minor,
                 props.total_memory / 1024 ** 3)


# ---------------------------------------------------------------------------
# Dataset
# SFTTrainer expects each sample to have:
#   "images"   : list of PIL Images
#   "messages" : OpenAI-style chat list
# It calls processor.apply_chat_template + processor internally.
# ---------------------------------------------------------------------------

class FormDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.records = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image = Image.open(record["image"]).convert("RGB")
        fields_json = json.dumps(record["fields"], ensure_ascii=False)

        return {
            "images": [image],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": INSTRUCTION},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": fields_json}],
                },
            ],
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune SmolVLM-256M for form field extraction"
    )
    parser.add_argument("--data", default="data/cleaned/train.jsonl")
    parser.add_argument("--output", default="outputs/smolvlm-form-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=4096,
                        help="Max token length per sample (SmolVLM image tokens alone are ~1088+)")
    args = parser.parse_args()

    _check_deps()

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig

    if not Path(args.data).exists():
        log.error("Training data not found: %s  —  run clean_annotations.py first", args.data)
        sys.exit(1)

    # ── Load processor & model ───────────────────────────────────────────
    log.info("Loading processor…")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    log.info("Loading model in fp16…")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if torch.cuda.is_available():
        log.info("VRAM after model load: %.2f GB",
                 torch.cuda.memory_allocated() / 1024 ** 3)

    # ── Freeze vision encoder ────────────────────────────────────────────
    vision_frozen = False
    for attr_path in ("model.vision_model", "vision_model", "vision_tower"):
        enc = model
        for part in attr_path.split("."):
            enc = getattr(enc, part, None)
            if enc is None:
                break
        if enc is not None:
            enc.requires_grad_(False)
            log.info("Froze vision encoder at model.%s", attr_path)
            vision_frozen = True
            break
    if not vision_frozen:
        log.warning("Could not locate vision encoder — all parameters remain trainable")

    # ── LoRA config ──────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ── Dataset ──────────────────────────────────────────────────────────
    dataset = FormDataset(args.data)
    log.info("Loaded %d training samples", len(dataset))

    # ── Training config ──────────────────────────────────────────────────
    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        optim="adamw_torch",          # paged_adamw_8bit requires bitsandbytes (unsupported on 940MX)
        fp16=True,
        bf16=False,
        max_grad_norm=1.0,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        max_length=args.max_length,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    # ── SFTTrainer ───────────────────────────────────────────────────────
    # processing_class=processor tells SFTTrainer to handle image tokenization.
    # peft_config applies LoRA internally (do NOT call get_peft_model separately).
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=lora_config,
    )

    log.info("Trainable parameters:")
    trainer.model.print_trainable_parameters()

    log.info("Starting training…")
    trainer.train()

    # ── Save ─────────────────────────────────────────────────────────────
    out_path = Path(args.output)
    trainer.model.save_pretrained(str(out_path))
    processor.save_pretrained(str(out_path))
    log.info("LoRA adapter saved to %s", out_path)

    if (out_path / "adapter_config.json").exists():
        log.info("Confirmed: adapter_config.json present")
    else:
        log.warning("adapter_config.json not found — check output directory")


if __name__ == "__main__":
    main()
