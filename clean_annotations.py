"""
clean_annotations.py

Converts FUNSD-style annotation JSONs to clean {question: answer} JSONL records.

Expected input format (each annotation JSON):
{
  "form": [
    {"id": 0, "text": "Full Name", "label": "question", "linking": [[0, 1]], "words": [...], "box": [...]},
    {"id": 1, "text": "John Doe",  "label": "answer",   "linking": [[0, 1]], "words": [...], "box": [...]}
  ]
}

Output JSONL (one line per annotation file):
{"image": "data/raw/images/form001.png", "fields": {"Full Name": "John Doe"}}

Usage:
    python clean_annotations.py [--ann-dir data/raw/annotations] [--img-dir data/raw/images]
                                [--out data/cleaned/train.jsonl]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def build_id_map(form_elements: list) -> dict:
    """Return {element_id: {"text": str, "label": str}} for all form elements."""
    return {
        elem["id"]: {"text": elem.get("text", "").strip(), "label": elem.get("label", "")}
        for elem in form_elements
    }


def extract_qa_pairs(form_elements: list, ann_path: str) -> dict:
    """
    Walk every element's linking array and collect {question_text: answer_text} pairs.

    Linking entries are [question_id, answer_id]. Both IDs must exist in the id_map
    and carry the expected labels, otherwise the pair is skipped with a warning.
    """
    id_map = build_id_map(form_elements)
    pairs: dict[str, str] = {}
    seen_links: set[tuple] = set()  # deduplicate identical linking pairs

    for elem in form_elements:
        for link in elem.get("linking", []):
            if len(link) != 2:
                log.warning("%s: malformed linking entry %s — skipping", ann_path, link)
                continue

            q_id, a_id = link
            key = (q_id, a_id)
            if key in seen_links:
                continue
            seen_links.add(key)

            if q_id not in id_map:
                log.warning("%s: question id %s not found — skipping pair", ann_path, q_id)
                continue
            if a_id not in id_map:
                log.warning("%s: answer id %s not found — skipping pair", ann_path, a_id)
                continue

            q_entry = id_map[q_id]
            a_entry = id_map[a_id]

            if q_entry["label"] != "question":
                continue  # link direction doesn't match expected roles
            if a_entry["label"] != "answer":
                continue

            q_text = q_entry["text"]
            a_text = a_entry["text"]

            if not q_text:
                log.warning("%s: empty question text for id %s — skipping", ann_path, q_id)
                continue

            pairs[q_text] = a_text  # last answer wins if key collides

    return pairs


# ---------------------------------------------------------------------------
# File-level processing
# ---------------------------------------------------------------------------

def clean_file(json_path: Path, img_dir: Path) -> dict | None:
    """
    Process one annotation JSON file.

    Returns a record dict {"image": str, "fields": dict} or None if no valid
    QA pairs were found.
    """
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read %s: %s — skipping", json_path.name, exc)
        return None

    form_elements = data.get("form", [])
    if not form_elements:
        log.warning("%s: no 'form' key or empty form — skipping", json_path.name)
        return None

    pairs = extract_qa_pairs(form_elements, str(json_path.name))

    if not pairs:
        log.warning("%s: no valid question-answer pairs found — skipping", json_path.name)
        return None

    # Derive matching image path: same stem, look for common image extensions
    image_path: Path | None = None
    for ext in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        candidate = img_dir / (json_path.stem + ext)
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        log.warning("%s: no matching image found in %s — skipping", json_path.name, img_dir)
        return None

    return {"image": str(image_path), "fields": pairs}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Clean FUNSD-style annotation JSONs to JSONL")
    parser.add_argument("--ann-dir", default="data/raw/annotations",
                        help="Directory containing annotation JSON files")
    parser.add_argument("--img-dir", default="data/raw/images",
                        help="Directory containing form images")
    parser.add_argument("--out", default="data/cleaned/train.jsonl",
                        help="Output JSONL file path")
    args = parser.parse_args()

    ann_dir = Path(args.ann_dir)
    img_dir = Path(args.img_dir)
    out_path = Path(args.out)

    if not ann_dir.exists():
        log.error("Annotation directory not found: %s", ann_dir)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    json_files = sorted(ann_dir.glob("*.json"))
    if not json_files:
        log.error("No JSON files found in %s", ann_dir)
        sys.exit(1)

    total = len(json_files)
    written = 0
    skipped = 0

    with open(out_path, "w", encoding="utf-8") as out_f:
        for json_path in json_files:
            record = clean_file(json_path, img_dir)
            if record is None:
                skipped += 1
            else:
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"\nCleaning complete.")
    print(f"  Total processed : {total}")
    print(f"  Written         : {written}")
    print(f"  Skipped         : {skipped}")
    print(f"  Output          : {out_path}")


if __name__ == "__main__":
    main()
