import argparse
import csv
import jiwer
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    refs = []
    preds = []
    
    with open(args.predictions_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ref = row.get("reference", "").strip()
            pred = row.get("prediction", "").strip()
            
            # jiwer handles empty strings poorly, provide fallback
            if not ref: ref = "<empty>"
            if not pred: pred = "<empty>"
                
            refs.append(ref)
            preds.append(pred)

    wer = jiwer.wer(refs, preds)
    wer_pct = round(wer * 100, 2)

    print(f"WER for {args.label}: {wer_pct}%")

    out_csv = Path(args.predictions_csv).parent / "wer_results.csv"
    
    # Append to wer_results.csv or create it
    write_header = not out_csv.exists()
    
    with open(out_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Model Label", "WER (%)"])
        writer.writerow([args.label, wer_pct])

if __name__ == "__main__":
    main()
