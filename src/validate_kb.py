# src/validate_kb.py
# Run this before ingestion to catch KB issues early

from pathlib import Path
from src.config import DATA_DIR, TRANSCRIPT_METADATA_FIELDS

def validate_kb():
    files = sorted(DATA_DIR.glob("call_*.txt"))
    print(f"Found {len(files)} transcript files.")

    errors = []
    for f in files:
        content = f.read_text(encoding="utf-8")
        for field in TRANSCRIPT_METADATA_FIELDS:
            if field + ":" not in content:
                errors.append(f"{f.name}: Missing field '{field}'")
        if "---" not in content:
            errors.append(f"{f.name}: Missing dialogue separator '---'")
        if content.count("Customer:") < 3:
            errors.append(f"{f.name}: Too few dialogue turns (< 3 Customer lines)")

    if errors:
        print("\n❌ Validation Errors:")
        for e in errors:
            print(f"  • {e}")
    else:
        print(f"\n✅ All {len(files)} transcripts passed validation.")

    return len(errors) == 0

if __name__ == "__main__":
    validate_kb()
