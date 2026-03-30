import argparse
import csv
import re
from pathlib import Path

def classify_error(ref: str, pred: str) -> str:
    """A simplistic heuristic rule set to classify errors."""
    ref_words = set(ref.split())
    pred_words = set(pred.split())
    
    # 1. English/Alphanumeric in reference vs pure Hindi in pred (or vice-versa)
    has_english_ref = bool(re.search(r'[A-Za-z0-9]', ref))
    has_english_pred = bool(re.search(r'[A-Za-z0-9]', pred))
    if has_english_ref != has_english_pred:
        return "Code-switching / English-Hindi Script Mismatch"
    
    # 2. Punctuation handling
    ref_punct_count = len(re.findall(r'[।\,\.\?\!-]', ref))
    pred_punct_count = len(re.findall(r'[।\,\.\?\!-]', pred))
    if abs(ref_punct_count - pred_punct_count) > 2:
        return "Punctuation Mismatch"
    
    # 3. Truncation or Hallucination (length mismatch)
    if len(pred_words) < 0.5 * len(ref_words):
        return "Truncation / Missing Words"
    if len(pred_words) > 1.5 * len(ref_words):
        return "Hallucination / Repeated Words"
        
    return "Phonetic / Spelling Variation"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--error_samples_csv", required=True)
    parser.add_argument("--out_report_md", required=True)
    args = parser.parse_args()

    taxonomy_counts = {}
    taxonomy_examples = {}

    with open(args.error_samples_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = classify_error(row["reference"], row["prediction"])
            taxonomy_counts[cat] = taxonomy_counts.get(cat, 0) + 1
            
            if cat not in taxonomy_examples:
                taxonomy_examples[cat] = []
            
            if len(taxonomy_examples[cat]) < 5:
                taxonomy_examples[cat].append(row)

    # Build Markdown Report
    lines = []
    lines.append("# Error Taxonomy Report\n")
    lines.append("Based on our sampled errors, we observed the following categories:\n")
    
    # Sort categories by frequency
    sorted_cats = sorted(taxonomy_counts.items(), key=lambda x: x[1], reverse=True)
    
    for rank, (cat, count) in enumerate(sorted_cats, 1):
        lines.append(f"## {rank}. {cat} (Count: {count})")
        lines.append(f"These errors typically involve: {cat.lower()}.\n")
        
        lines.append("### Examples:\n")
        for i, ex in enumerate(taxonomy_examples[cat], 1):
            lines.append(f"**Example {i}**")
            lines.append(f"- **Reference**: `{ex['reference']}`")
            lines.append(f"- **Prediction**: `{ex['prediction']}`")
            lines.append(f"- **WER**: `{ex['wer']}`")
            lines.append(f"- **Reasoning**: Automatic classification assigned this to {cat}.\n")

    Path(args.out_report_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote taxonomy report to {args.out_report_md}")

if __name__ == "__main__":
    main()
