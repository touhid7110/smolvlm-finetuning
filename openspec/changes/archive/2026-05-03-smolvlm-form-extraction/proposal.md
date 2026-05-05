## Why

We have a dataset of form images with annotations and want to fine-tune SmolVLM-256M on a local NVIDIA 940MX (2 GB VRAM) to perform structured field extraction — given a form image, output a JSON object mapping each field name to its filled value. The raw annotations are not in a clean key-value format and must be preprocessed before training can begin.

## What Changes

- Add a data-cleaning script that reads raw annotation JSONs and produces a clean `{question: answer}` mapping by resolving `linking` associations
- Add a fine-tuning script that trains SmolVLM-256M-Instruct with QLoRA 4-bit quantization on the cleaned dataset
- Add an inference script that accepts a form image and returns a structured JSON of extracted fields

## Capabilities

### New Capabilities

- `data-cleaning`: Parse raw annotation JSONs (which include bounding boxes, linking arrays, and metadata), extract only `{question: answer}` pairs via the `linking` field, and write cleaned JSONL for training
- `smolvlm-finetuning`: Fine-tune SmolVLM-256M-Instruct using QLoRA 4-bit on a dataset of form images + cleaned JSON annotations, targeting the 2 GB VRAM constraint of the 940MX
- `form-field-inference`: Load the fine-tuned checkpoint and run inference on a form image, returning a `{field_name: value}` JSON

### Modified Capabilities

## Impact

- New Python scripts added to the project root (or `src/`)
- New dependencies: `transformers`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `datasets`
- Training data directory expected at a configurable path (e.g., `data/raw/` and `data/cleaned/`)
- GPU constraint: must fit within 2 GB VRAM — requires `load_in_4bit=True`, `gradient_checkpointing=True`, `batch_size=1`, and frozen vision encoder
