# Hindi ASR Optimization Implementation Plan

## Goal Description
Implement the complete pipeline requested in the assignment for Hindi ASR Optimization using Whisper-small. This involves preprocessing the provided dataset by fixing broken URLs, fine-tuning the model, evaluating on the FLEURS test dataset, building an error taxonomy, and implementing a cleanup fix.

## Architecture & Proposed Changes

I will implement the `src/` modules that [main.py](file:///c:/Users/jyoth/Downloads/ASR%20Optimization%20and%20Error%20Analysis%20using%20Whisper-small/main.py) relies on:

### Data Ingestion
#### [NEW] src/data_ingestion/download_data.py
- Read the provided CSV manifest.
- Correct the URLs by replacing `joshtalks-data-collection/hq_data/hi/` with `upload_goai/`.
- Download the [.wav](file:///c:/Users/jyoth/Downloads/ASR%20Optimization%20and%20Error%20Analysis%20using%20Whisper-small/data/raw/audio/542785.wav) audio files and [.json](file:///c:/Users/jyoth/Downloads/ASR%20Optimization%20and%20Error%20Analysis%20using%20Whisper-small/data/processed/val.json) transcription and metadata files concurrently using `requests` to `data/raw/audio`, `data/raw/transcripts`, and `data/raw/metadata`.

#### [NEW] src/data_ingestion/build_dataset.py
- Read downloaded JSON transcripts to extract text.
- Match audio files with transcripts based on `recording_id`.
- Split into `train` (80%), `val` (10%), and `test` (10%) sets.
- Save as `data/processed/train.json`, `val.json`, and `test.json` containing `{"audio_path": ..., "sentence": ...}`.

### Modeling
#### [NEW] src/modeling/train_whisper.py
- Load `openai/whisper-small` processor and model.
- Load the processed train and val JSONs as a HuggingFace `Dataset`, mapping audio paths to loaded audio arrays using `librosa` or `datasets.Audio`.
- Set up a data collator for sequence-to-sequence evaluation.
- Configure HuggingFace `Seq2SeqTrainer` to train the model using hyper-parameters passed from `main.py`, saving checkpoints to `results/whisper_finetuned`.

### Evaluation
#### [NEW] src/evaluation/evaluate_fleurs.py
- Load the `google/fleurs` dataset for the `hi_in` configuration, specifically the `test` split.
- Run inference using the `--model_name_or_path` (baseline or fine-tuned model).
- Save results containing `[id, reference, prediction]` to a CSV file.
- Support an `--apply_cleanup` flag to apply fixes proposed during error analysis.

#### [NEW] src/evaluation/compute_wer.py
- Load predictions CSV and compute Word Error Rate (WER) using `jiwer`.
- Append results to `results/wer_results.csv`.

### Error Analysis
#### [NEW] src/error_analysis/sample_errors.py
- Compute sentence-level WER for the fine-tuned model's predictions.
- Systematically sample 25 utterances with highest WER (filtering out WER > 2.0 to avoid complete outliers if needed, or taking a stratified sample).
- Output to `results/error_samples.csv`.

#### [NEW] src/error_analysis/taxonomy.py
- Automatically generate a markdown report `results/taxonomy_report.md` by defining rule-based categories (e.g., Code-switching/English words in Hindi script, spelling variations, halant errors, punctuation mismatch) and grouping the 25 errors into these buckets.
- Include 3-5 examples per category with reference, generation, and reasoning.

#### [NEW] src/error_analysis/fixes.py
- Implement a practical cleanup methodology (e.g., a regex text normalizer to handle English words, punctuation stripping, or number expansion).
- Show the before/after WER on the 10 corresponding errors in `results/cleanup_examples.md`.

## Verification Plan
### Automated Tests
- Run `python main.py run_all --limit 5 --max_samples 5 --num_train_epochs 0.1` locally to verify the entire pipeline (downloading, building, low-epoch training, evaluating, analyzing) executes successfully.

### Manual Verification
- Review the generated `results/taxonomy_report.md` and `results/cleanup_examples.md` to ensure they meet the assignment's qualitative criteria.
