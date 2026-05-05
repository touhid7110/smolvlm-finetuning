## ADDED Requirements

### Requirement: Parse raw annotation JSON and extract linked QA pairs
The system SHALL read each annotation JSON file, build an id-to-text map from the `words` array, then for every `[question_id, answer_id]` pair in any word's `linking` array produce exactly one key-value entry where the key is the concatenated text of all words whose `id` matches `question_id` and whose `label` is `"question"`, and the value is the concatenated text of all words whose `id` matches `answer_id` and whose `label` is `"answer"`.

#### Scenario: Valid annotation with one linked pair
- **WHEN** an annotation JSON contains two word groups linked as `[q_id, a_id]` with question text "Full Name" and answer text "John Doe"
- **THEN** the cleaned output for that annotation SHALL contain `{"Full Name": "John Doe"}`

#### Scenario: Annotation with multiple linked pairs
- **WHEN** an annotation JSON contains three `linking` pairs covering different question-answer groups
- **THEN** the cleaned output SHALL contain all three key-value pairs as a single JSON object

#### Scenario: Word group with multiple tokens
- **WHEN** a question group with `id=5` has two word tokens "Date" and "of Birth" both labeled `"question"`
- **THEN** the key SHALL be `"Date of Birth"` (tokens joined by single space in their array order)

### Requirement: Skip and log annotations with no valid linking pairs
The system SHALL skip any annotation file where zero valid `[question_id, answer_id]` pairs are found and log the filename and reason.

#### Scenario: Annotation with empty linking arrays
- **WHEN** all words in an annotation have an empty `linking` list
- **THEN** the file SHALL be skipped and a warning logged with the filename

#### Scenario: Annotation where linked IDs reference non-existent words
- **WHEN** a `linking` entry references an `id` not present in the `words` array
- **THEN** that specific pair SHALL be skipped and a warning logged; other valid pairs in the same file SHALL still be written

### Requirement: Write cleaned output to JSONL
The system SHALL write one JSON object per line to an output JSONL file, where each line is `{"image": "<relative_image_path>", "fields": {<question: answer pairs>}}`.

#### Scenario: Successful write of cleaned records
- **WHEN** 100 annotation files are processed and 90 yield valid pairs
- **THEN** the output JSONL SHALL contain exactly 90 lines

#### Scenario: Output directory does not exist
- **WHEN** the configured output directory does not exist at run time
- **THEN** the script SHALL create it automatically before writing

### Requirement: Report cleaning summary on completion
The system SHALL print a summary showing total files processed, records written, and records skipped.

#### Scenario: Cleaning run completes
- **WHEN** the cleaning script finishes processing all files
- **THEN** it SHALL print counts: total / written / skipped to stdout
