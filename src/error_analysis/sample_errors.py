import argparse
import csv
import jiwer
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--target_k", type=int, default=25)
    args = parser.parse_args()

    results = []
    with open(args.predictions_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ref = row["reference"].strip()
            pred = row["prediction"].strip()
            
            if not ref: ref = "<empty>"
            if not pred: pred = "<empty>"
            
            try:
                wer = jiwer.wer(ref, pred)
            except:
                wer = 1.0 # fallback
                
            row["wer"] = wer
            results.append(row)

    # Strategy: Sort by WER descending.
    # We want utterances with errors, but maybe not WER=10.0 (where it just predicts empty string or gibberish).
    # Let's filter to WER > 0 and WER <= 1.0, then sample systematically (e.g., every Nth) or top-K worst.
    
    error_subset = [r for r in results if r["wer"] > 0 and r["wer"] <= 1.5]
    error_subset.sort(key=lambda x: x["wer"], reverse=True)

    # Systematically sample 25
    sampled = []
    if len(error_subset) <= args.target_k:
        sampled = error_subset
    else:
        # e.g., stratified by severity (every N-th)
        step = max(1, len(error_subset) // args.target_k)
        sampled = error_subset[::step][:args.target_k]

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "reference", "prediction", "wer"])
        writer.writeheader()
        writer.writerows(sampled)

    print(f"Sampled {len(sampled)} errors out of {len(results)} total predictions to {args.out_csv}")

if __name__ == "__main__":
    main()
