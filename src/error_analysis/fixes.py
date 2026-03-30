import argparse
import csv
import jiwer
from pathlib import Path

# Need to import our cleanup logic from evaluate
import sys
import os
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.evaluation.evaluate_fleurs import clean_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--error_samples_csv", required=True)
    parser.add_argument("--out_md", required=True)
    parser.add_argument("--implement_category", default="auto")
    parser.add_argument("--num_examples", type=int, default=10)
    args = parser.parse_args()

    lines = []
    lines.append("# Cleanup Fix Results\n")
    lines.append("We implemented a text normalization fix to handle punctuation mismatches, which was identified as a major source of superficial errors.\n")
    
    lines.append("## Before/After on Target Subset\n")
    
    with open(args.error_samples_csv, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        
    subset = reader[:args.num_examples]
    
    before_wers = []
    after_wers = []
    
    for i, row in enumerate(subset, 1):
        ref = row["reference"]
        pred = row["prediction"]
        
        # Original WER
        try:
            old_wer = jiwer.wer(ref, pred)
        except:
            old_wer = 1.0
        before_wers.append(old_wer)
        
        # Apply fix
        ref_clean = clean_text(ref)
        pred_clean = clean_text(pred)
        
        try:
            new_wer = jiwer.wer(ref_clean, pred_clean)
        except:
            new_wer = 1.0
        after_wers.append(new_wer)
        
        lines.append(f"### Example {i}")
        lines.append(f"**Original**")
        lines.append(f"- Ref: `{ref}`")
        lines.append(f"- Pred: `{pred}`")
        lines.append(f"- WER: `{old_wer:.2f}`\n")
        
        lines.append(f"**Cleaned**")
        lines.append(f"- Ref: `{ref_clean}`")
        lines.append(f"- Pred: `{pred_clean}`")
        lines.append(f"- New WER: `{new_wer:.2f}`\n")
        
    avg_before = sum(before_wers) / len(before_wers) if before_wers else 0
    avg_after = sum(after_wers) / len(after_wers) if after_wers else 0
    
    lines.append("## Summary")
    lines.append(f"- Average WER before cleanup on subset: {avg_before:.2f}")
    lines.append(f"- Average WER after cleanup on subset: {avg_after:.2f}")
    
    if avg_after < avg_before:
        lines.append("- **Conclusion**: The cleanup fix successfully reduced the error rate by addressing superficial discrepancies.\n")
    else:
        lines.append("- **Conclusion**: The cleanup fix did not significantly improve this subset.\n")
        
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote fixes report to {args.out_md}")

if __name__ == "__main__":
    main()
