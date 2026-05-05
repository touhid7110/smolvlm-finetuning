## ADDED Requirements

### Requirement: Load base model and merge LoRA adapter for inference
The system SHALL load `HuggingFaceTB/SmolVLM-256M-Instruct` in 4-bit mode and apply the saved LoRA adapter from the configured checkpoint directory using `PeftModel.from_pretrained`.

#### Scenario: Inference setup succeeds
- **WHEN** the inference script is run with a valid adapter path
- **THEN** the model and processor SHALL load without error and be ready for a forward pass

#### Scenario: Adapter path does not exist
- **WHEN** the specified adapter directory is missing
- **THEN** the script SHALL raise a `FileNotFoundError` with the missing path in the message

### Requirement: Accept a form image and return structured JSON
The system SHALL accept a single image file path as input, process it through the SmolVLM processor with the fixed instruction prompt, generate a response, and return a Python dict parsed from the model's output JSON string.

#### Scenario: Model returns valid JSON
- **WHEN** the model generates `{"Name": "Alice", "Date": "2024-01-01"}`
- **THEN** the inference function SHALL return `{"Name": "Alice", "Date": "2024-01-01"}` as a Python dict

#### Scenario: Model output is not valid JSON
- **WHEN** the model generates a response that cannot be parsed as JSON
- **THEN** the inference function SHALL return `{"raw_output": "<model response string>"}` and log a warning

### Requirement: Expose inference via command-line interface
The system SHALL provide a CLI entry point (`python infer.py --image <path> [--adapter <path>]`) that prints the resulting JSON to stdout.

#### Scenario: CLI invocation with image path
- **WHEN** the user runs `python infer.py --image data/raw/images/form1.png`
- **THEN** the script SHALL print a JSON object to stdout and exit with code 0

#### Scenario: CLI invocation without required --image argument
- **WHEN** the user runs `python infer.py` without `--image`
- **THEN** the script SHALL print a usage error and exit with code 2
