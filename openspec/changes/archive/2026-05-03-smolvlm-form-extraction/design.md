## Context

The host machine has an NVIDIA 940MX with 2 GB VRAM. PyTorch 2.11+cu126 is installed. The goal is to fine-tune SmolVLM-256M-Instruct (the smallest SmolVLM variant) on a custom dataset of form images so that the model outputs a `{field_name: value}` JSON when given a form image.

Raw training data is in FUNSD/DocVQA-style JSON annotation files where each word token has a `label` (`question` or `answer`) and a `linking` array of `[question_id, answer_id]` pairs. The annotations also contain bounding boxes and other metadata that must be discarded.

## Goals / Non-Goals

**Goals:**
- Data cleaning script that converts raw annotation JSONs to clean `{question: answer}` JSONL pairs
- Fine-tuning pipeline for SmolVLM-256M-Instruct using QLoRA 4-bit, fitting within 2 GB VRAM
- Inference script that loads the fine-tuned LoRA checkpoint and returns structured JSON from a form image

**Non-Goals:**
- Multi-GPU or cloud training
- Support for SmolVLM-2B or Qwen2.5-VL-7B on this hardware
- A web API or UI for inference
- Evaluation/benchmarking pipeline (out of scope for this change)

## Decisions

### Decision 1: SmolVLM-256M-Instruct as base model
**Choice**: SmolVLM-256M-Instruct  
**Rationale**: It is the only model that fits in 2 GB VRAM with QLoRA 4-bit. SmolVLM-2B requires ≥ 4 GB. The instruct variant provides a chat template, simplifying prompt construction.  
**Alternative considered**: SmolVLM-2B with aggressive memory reduction — rejected because 2 GB is insufficient even with gradient checkpointing.

### Decision 2: QLoRA 4-bit via bitsandbytes
**Choice**: `load_in_4bit=True` with `BitsAndBytesConfig`, LoRA applied only to language model linear layers (not the vision encoder)  
**Rationale**: Reduces model memory from ~500 MB to ~250 MB leaving headroom for activations and optimizer state. Freezing the vision encoder further reduces trainable parameter count.  
**Alternative considered**: Full fine-tuning in fp16 — requires ~1 GB for weights alone, no room for activations at batch_size=1.

### Decision 3: Prompt format for form extraction
**Choice**: Single-turn chat format — user message contains the image + instruction text `"Extract all form fields as JSON: {field_name: value}"`, assistant response is the raw JSON string.  
**Rationale**: SmolVLM-Instruct's processor handles image tokens automatically. Keeping the task instruction identical between training and inference minimizes distribution shift.

### Decision 4: Data cleaning via `linking` field
**Choice**: Build an id-to-word map, then for each `[q_id, a_id]` pair in `linking`, concatenate all words with that id and label=`question` as the key, and all words with id and label=`answer` as the value.  
**Rationale**: The `linking` array is the only reliable signal for pairing questions to answers in FUNSD-style annotations. Text concatenation order follows word-level `id` ordering within the same link group.

### Decision 5: Training with SFTTrainer from TRL
**Choice**: `trl.SFTTrainer` with `DataCollatorForSeq2Seq`  
**Rationale**: SFTTrainer handles loss masking (only compute loss on assistant tokens) out of the box, which is critical for instruction fine-tuning. It also integrates directly with PEFT LoRA configs.

## Risks / Trade-offs

- **[Risk] 2 GB VRAM is extremely tight** → Mitigation: `batch_size=1`, `gradient_accumulation_steps=8`, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, and `max_seq_length` capped at 512 tokens. Monitor with `torch.cuda.memory_summary()`.
- **[Risk] 940MX is Maxwell architecture (CUDA 5.0), bitsandbytes may have limited support** → Mitigation: Test bitsandbytes installation early; fall back to fp16 (no 4-bit) if CUDA capability check fails — this increases memory usage but is still possible with very short sequences.
- **[Risk] Cleaned annotation quality depends on `linking` completeness** → Mitigation: Log and skip annotation files where no `linking` pairs are found; report count of cleaned vs. skipped samples.
- **[Risk] Form images may vary widely in size** → Mitigation: SmolVLM's processor resizes images to a fixed resolution; no additional preprocessing required.

## Migration Plan

1. Install fine-tuning dependencies: `pip install transformers peft bitsandbytes accelerate trl datasets Pillow`
2. Place raw annotation JSONs in `data/raw/annotations/` and images in `data/raw/images/`
3. Run `python clean_annotations.py` → produces `data/cleaned/train.jsonl`
4. Run `python finetune.py` → saves LoRA adapter to `outputs/smolvlm-form-lora/`
5. Run `python infer.py --image <path>` to test inference

Rollback: The base model is unchanged; deleting `outputs/` reverts to the pre-fine-tuned state.

## Open Questions

- What is the exact annotation JSON schema of the training data? (Assumed FUNSD-style with `words`, `label`, `linking`, `id` fields — confirm before implementing `clean_annotations.py`)
- Are multiple answer words within one link group separated by spaces, or is concatenation order defined by bounding-box position?
