## 1. Environment Setup

- [ ] 1.1 Install fine-tuning dependencies: `pip install transformers peft bitsandbytes accelerate trl datasets Pillow`
- [x] 1.2 Verify bitsandbytes works on 940MX by running a quick 4-bit load test
- [x] 1.3 Create project directory structure: `data/raw/annotations/`, `data/raw/images/`, `data/cleaned/`, `outputs/`

## 2. Data Cleaning Script (`clean_annotations.py`)

- [ ] 2.1 Inspect a sample raw annotation JSON to confirm the `words`, `label`, `linking`, and `id` field structure
- [x] 2.2 Implement `build_id_to_text(words)` — maps each word `id` to its text and label
- [x] 2.3 Implement `extract_qa_pairs(annotation)` — iterates `linking` arrays, joins tokens per id group, returns `{question: answer}` dict
- [x] 2.4 Implement `clean_file(json_path, image_dir)` — loads one annotation JSON, calls `extract_qa_pairs`, returns a record dict or `None` if no pairs found
- [x] 2.5 Implement main loop: glob all annotation JSONs, call `clean_file`, write valid records as JSONL lines to `data/cleaned/train.jsonl`
- [x] 2.6 Add skip-and-log logic for files with no valid pairs or broken link IDs
- [x] 2.7 Print cleaning summary (total / written / skipped) on completion
- [ ] 2.8 Test on 5 sample annotations and verify output JSONL is correct

## 3. Fine-Tuning Script (`finetune.py`)

- [x] 3.1 Load `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)`
- [x] 3.2 Load `AutoModelForVision2Seq` and `AutoProcessor` for `HuggingFaceTB/SmolVLM-256M-Instruct`
- [x] 3.3 Freeze vision encoder parameters (`model.model.vision_model.requires_grad_(False)`)
- [x] 3.4 Configure `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj","v_proj"])`
- [x] 3.5 Apply `get_peft_model` and confirm trainable params < 5M via `print_trainable_parameters()`
- [x] 3.6 Implement `FormDataset` — loads JSONL, opens image, formats as chat using processor's `apply_chat_template`, masks loss on non-assistant tokens
- [x] 3.7 Configure `TrainingArguments` with `batch_size=1`, `gradient_accumulation_steps=8`, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, `fp16=True`, `num_train_epochs=3`
- [x] 3.8 Instantiate `SFTTrainer` with model, dataset, and data collator; run `trainer.train()`
- [x] 3.9 Save LoRA adapter to `outputs/smolvlm-form-lora/` and confirm `adapter_config.json` exists

## 4. Inference Script (`infer.py`)

- [x] 4.1 Implement `load_model(adapter_path)` — loads base model in 4-bit and merges LoRA adapter via `PeftModel.from_pretrained`
- [x] 4.2 Implement `run_inference(model, processor, image_path)` — applies chat template with image and instruction prompt, generates response, returns parsed JSON dict
- [x] 4.3 Add JSON parse fallback: if output is not valid JSON, return `{"raw_output": <string>}` and log warning
- [x] 4.4 Add `argparse` CLI with `--image` (required) and `--adapter` (optional, default `outputs/smolvlm-form-lora/`)
- [ ] 4.5 Test inference on one held-out form image and verify output is a populated JSON dict
