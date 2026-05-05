## ADDED Requirements

### Requirement: Load SmolVLM-256M-Instruct in 4-bit quantization
The system SHALL load `HuggingFaceTB/SmolVLM-256M-Instruct` using `BitsAndBytesConfig` with `load_in_4bit=True` and freeze the vision encoder so that only the language model layers receive LoRA adapters.

#### Scenario: Model loads within 2 GB VRAM
- **WHEN** the fine-tuning script starts on a machine with a 940MX (2 GB VRAM)
- **THEN** the model SHALL load without OOM error and `torch.cuda.memory_allocated()` SHALL remain below 1.8 GB after model load

#### Scenario: bitsandbytes unavailable or unsupported
- **WHEN** `bitsandbytes` import fails or CUDA capability is below the required threshold
- **THEN** the script SHALL raise a clear error message instructing the user to check the install guide

### Requirement: Apply LoRA to language model linear layers only
The system SHALL configure a `LoraConfig` targeting the query and value projection layers of the language model (`q_proj`, `v_proj`) with `r=8`, `lora_alpha=16`, and `lora_dropout=0.05`.

#### Scenario: LoRA adapter is applied
- **WHEN** `get_peft_model` is called with the above config
- **THEN** `model.print_trainable_parameters()` SHALL report fewer than 5 million trainable parameters

### Requirement: Format each training sample as a single-turn instruction chat
The system SHALL format every training example as a chat with one user message containing the image and the fixed instruction `"Extract all form fields as JSON: {field_name: value}"` and one assistant message containing the JSON string of `fields` from the cleaned JSONL.

#### Scenario: Sample formatted correctly
- **WHEN** a training record has `image` path and `fields` `{"Name": "Alice"}`
- **THEN** the tokenized input SHALL include the image tokens, the instruction text, and the assistant response `{"Name": "Alice"}` with loss masked on all tokens before the assistant turn

### Requirement: Train with memory-safe hyperparameters
The system SHALL use `TrainingArguments` with `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, `fp16=True`, and `max_grad_norm=1.0`.

#### Scenario: Training runs one epoch without OOM
- **WHEN** training starts on the 940MX with at least 10 training samples
- **THEN** the trainer SHALL complete at least one gradient update step without CUDA out-of-memory error

### Requirement: Save LoRA adapter checkpoint after training
The system SHALL call `model.save_pretrained(output_dir)` to save only the LoRA adapter weights (not the full model) to the configured output directory.

#### Scenario: Checkpoint saved
- **WHEN** training completes
- **THEN** the output directory SHALL contain `adapter_config.json` and `adapter_model.safetensors` (or `.bin`)
