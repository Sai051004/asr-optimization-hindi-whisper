import argparse
import csv
import os
import re

import torch
from datasets import Audio, load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from tqdm import tqdm

def clean_text(text: str) -> str:
    """Implement a cleanup method for the predicted strings (and optionally references).
       For Hindi, we might want to strip punctuation, handle english numbers, etc.
    """
    if not text:
        return ""
    text = text.replace("।", " ")
    text = re.sub(r'[\,\.\?\!\-\;\"\'\:]', ' ', text)
    # Extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _extract_reference(item: dict) -> str:
    """
    FLEURS schema can vary by datasets version/cache state.
    Prefer common reference fields in a safe fallback order.
    """
    for key in ("raw_transcription", "transcription", "normalized_transcription", "text"):
        if key in item and item[key]:
            return str(item[key])
    raise KeyError(f"No reference transcription key found in sample. Keys: {list(item.keys())}")


def _load_fleurs_hi_test() -> tuple:
    """
    Load Hindi FLEURS test split with the modern supported API:
      load_dataset("google/fleurs", name="hi_in", split="test")

    If local cache/old library state still triggers legacy script errors,
    raise a clear actionable message for dependency pinning.
    """
    # Attempt 1: standard modern API.
    try:
        dataset = load_dataset("google/fleurs", name="hi_in", split="test")
        return dataset, "hi_in"
    except Exception as e_standard:
        msg = str(e_standard)

        # Attempt 2: force parquet-converted revision (avoids legacy dataset script path).
        # This is useful when local cache has stale `fleurs.py` metadata.
        if "Dataset scripts are no longer supported" in msg:
            try:
                dataset = load_dataset(
                    "google/fleurs",
                    name="hi_in",
                    split="test",
                    revision="refs/convert/parquet",
                )
                return dataset, "hi_in@refs/convert/parquet"
            except Exception:
                pass

            # Attempt 3: read converted parquet files directly from HF.
            try:
                dataset = load_dataset(
                    "parquet",
                    data_files={
                        "test": "hf://datasets/google/fleurs@refs%2Fconvert%2Fparquet/hi_in/test/*.parquet"
                    },
                    split="test",
                )
                return dataset, "parquet:hi_in@refs/convert/parquet"
            except Exception:
                pass

            raise RuntimeError(
                "FLEURS load failed due to dataset script/cache incompatibility.\n"
                "Tried:\n"
                "  1) load_dataset('google/fleurs', name='hi_in', split='test')\n"
                "  2) same call with revision='refs/convert/parquet'\n"
                "  3) load_dataset('parquet', data_files=hf://.../hi_in/test/*.parquet)\n\n"
                "Please run these in your activated venv and retry:\n"
                "  python -m pip uninstall -y datasets huggingface_hub fsspec\n"
                "  python -m pip install datasets==2.14.6 huggingface_hub==0.36.2 fsspec==2023.10.0\n"
                "Then clear stale cache folder:\n"
                "  %USERPROFILE%\\.cache\\huggingface\\datasets\\google___fleurs\n"
            ) from e_standard

        # Any other error should be propagated as-is.
        raise

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--language", default="hi")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--apply_cleanup", action="store_true")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    if torch.cuda.is_available() and args.device != "cpu":
        device = "cuda"

    print(f"Loading processor and model from {args.model_name_or_path}...")
    try:
        processor = WhisperProcessor.from_pretrained(args.model_name_or_path, language="Hindi", task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(args.model_name_or_path).to(device)
    except Exception as e:
        # Fallback to base model processor if evaluating a custom model dir that doesn't have processor files
        processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="Hindi", task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(args.model_name_or_path).to(device)

    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="Hindi", task="transcribe")

    # For this assignment we evaluate Hindi (India) using the FLEURS config name `hi_in`.
    # If user passes `--language hi_in`, keep it; if `--language hi`, map to hi_in.
    fleurs_config = "hi_in" if args.language in ("hi", "hi_in") else args.language
    if fleurs_config != "hi_in":
        raise ValueError(
            f"Unsupported FLEURS config '{fleurs_config}' for this assignment. "
            "Use --language hi (or hi_in)."
        )

    print("Loading FLEURS dataset for hi_in...")
    dataset, loaded_cfg = _load_fleurs_hi_test()
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    if args.max_samples:
        dataset = dataset.select(range(min(len(dataset), args.max_samples)))

    results = []

    model.eval()
    with torch.no_grad():
        for i, item in enumerate(tqdm(dataset, desc="Evaluating")):
            audio = item["audio"]["array"]
            ref_text = _extract_reference(item)

            input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            predicted_ids = model.generate(
                input_features, 
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams
            )
            pred_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            if args.apply_cleanup:
                pred_text = clean_text(pred_text)
                ref_text = clean_text(ref_text)

            results.append({
                "id": item["id"],
                "reference": ref_text,
                "prediction": pred_text
            })

    # Save to CSV so compute_wer.py can read it directly.
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "reference", "prediction"])
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} predictions to {args.out_csv} (config={loaded_cfg})")

if __name__ == "__main__":
    main()
