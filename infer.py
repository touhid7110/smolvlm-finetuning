"""
infer.py

Run inference with a fine-tuned SmolVLM-256M LoRA adapter on a form image.

Usage:
    python infer.py --image data/raw/images/form001.png
    python infer.py --image form.png --adapter outputs/smolvlm-form-lora
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
INSTRUCTION = "Extract all form fields as JSON: {field_name: value}"
DEFAULT_ADAPTER = "outputs/smolvlm-form-lora"


# ---------------------------------------------------------------------------
# 4.1  Model loader
# ---------------------------------------------------------------------------

def load_model(adapter_path: str):
    """Load base model in fp16 and apply saved LoRA adapter."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel

    adapter_dir = Path(adapter_path)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir.resolve()}")

    log.info("Loading processor…")
    processor_src = str(adapter_dir) if (adapter_dir / "preprocessor_config.json").exists() else MODEL_ID
    processor = AutoProcessor.from_pretrained(processor_src)

    log.info("Loading base model %s in fp16…", MODEL_ID)
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    log.info("Applying LoRA adapter from %s…", adapter_dir)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    return model, processor


# ---------------------------------------------------------------------------
# 4.2 / 4.3  Inference
# ---------------------------------------------------------------------------

def run_inference(model, processor, image_path: str) -> dict:
    """
    Process a form image and return extracted fields as a dict.

    Returns {"raw_output": <str>} if the model response is not valid JSON.
    """
    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]

    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=prompt_text,
        images=[image],
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.1,
        )

    # Decode only the newly generated tokens (exclude prompt)
    input_len = inputs["input_ids"].shape[1]
    generated = output_ids[0][input_len:]
    response = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        log.warning("Model output is not valid JSON. Raw output returned.")
        return {"raw_output": response}


# ---------------------------------------------------------------------------
# 4.4  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract form fields from an image using a fine-tuned SmolVLM adapter"
    )
    parser.add_argument("--image", required=True, help="Path to the form image")
    parser.add_argument(
        "--adapter", default=DEFAULT_ADAPTER,
        help=f"Path to LoRA adapter directory (default: {DEFAULT_ADAPTER})"
    )
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"ERROR: Image not found: {args.image}", file=sys.stderr)
        sys.exit(2)

    model, processor = load_model(args.adapter)
    result = run_inference(model, processor, args.image)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
