from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def run_module(module: str, args: list[str]):
    import importlib
    print("Running natively:", module, args)
    old_argv = sys.argv
    sys.argv = [module] + args
    try:
        mod = importlib.import_module(module)
        mod.main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e
    finally:
        sys.argv = old_argv


def ensure_dirs():
    for p in ["data/raw/audio", "data/raw/transcripts", "data/raw/metadata", "data/processed", "results", "reports"]:
        (PROJECT_ROOT / p).mkdir(parents=True, exist_ok=True)


def read_text(path: Path) -> str:
    if not path.exists():
        return f"(missing: {path})"
    return path.read_text(encoding="utf-8")


def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preprocess", help="Q1a: download + build processed dataset")
    p_pre.add_argument("--manifest_csv", default=str(PROJECT_ROOT / "data/raw/metadata/FT Data - data.csv"))
    p_pre.add_argument("--language", default="hi")
    p_pre.add_argument("--limit", type=int, default=None)

    p_train = sub.add_parser("train", help="Q1b: fine-tune Whisper-small on Hindi")
    p_train.add_argument("--train_json", default=str(PROJECT_ROOT / "data/processed/train.json"))
    p_train.add_argument("--val_json", default=str(PROJECT_ROOT / "data/processed/val.json"))
    p_train.add_argument("--model_name_or_path", default="openai/whisper-small")
    p_train.add_argument("--output_dir", default=str(PROJECT_ROOT / "results/whisper_finetuned"))
    p_train.add_argument("--num_train_epochs", type=float, default=1.0)
    p_train.add_argument("--max_steps", type=int, default=None)
    p_train.add_argument("--learning_rate", type=float, default=1e-5)

    p_eval = sub.add_parser("evaluate", help="Q1b/Q1c: evaluate baseline vs fine-tuned on FLEURS Hindi test")
    p_eval.add_argument("--language", default="hi")
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--max_samples", type=int, default=None, help="Limit for faster CPU tests")
    p_eval.add_argument("--max_new_tokens", type=int, default=256)
    p_eval.add_argument("--num_beams", type=int, default=1)
    p_eval.add_argument("--baseline_model", default="openai/whisper-small")
    p_eval.add_argument("--finetuned_model_dir", default=str(PROJECT_ROOT / "results/whisper_finetuned"))
    p_eval.add_argument("--apply_cleanup", action="store_true", help="Apply cleanup pipeline during decoding")

    p_an = sub.add_parser("analyze", help="Q1d–Q1g: sample errors, taxonomy, propose/apply fixes")
    p_an.add_argument("--predictions_csv", default=str(PROJECT_ROOT / "results/fleurs_predictions_finetuned.csv"))
    p_an.add_argument("--target_k", type=int, default=25)
    p_an.add_argument("--implement_category", default="auto")
    p_an.add_argument("--cleanup_num_examples", type=int, default=10)

    p_all = sub.add_parser("run_all", help="Run preprocess -> train -> evaluate -> analyze")
    p_all.add_argument("--language", default="hi")
    p_all.add_argument("--limit", type=int, default=None, help="Limit downloads/building for quick iterations")
    p_all.add_argument("--num_train_epochs", type=float, default=1.0)
    p_all.add_argument("--max_steps", type=int, default=None)
    p_all.add_argument("--max_samples", type=int, default=10, help="Default small subset on CPU; increase for real evaluation")
    p_all.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if args.cmd == "preprocess":
        # Download audio + transcription JSON.
        download_args = ["--manifest_csv", args.manifest_csv, "--language", args.language]
        build_args = ["--manifest_csv", args.manifest_csv, "--language", args.language]
        if args.limit is not None:
            download_args += ["--limit", str(args.limit)]
            build_args += ["--limit", str(args.limit)]
        run_module(
            "src.data_ingestion.download_data",
            download_args,
        )
        # Build processed train/val/test JSON.
        run_module(
            "src.data_ingestion.build_dataset",
            build_args,
        )

    elif args.cmd == "train":
        train_args = [
            "--train_json",
            args.train_json,
            "--val_json",
            args.val_json,
            "--model_name_or_path",
            args.model_name_or_path,
            "--output_dir",
            args.output_dir,
            "--num_train_epochs",
            str(args.num_train_epochs),
            "--learning_rate",
            str(args.learning_rate),
        ]
        if args.max_steps is not None:
            train_args += ["--max_steps", str(args.max_steps)]
        run_module(
            "src.modeling.train_whisper",
            train_args,
        )

    elif args.cmd == "evaluate":
        out_base = str(PROJECT_ROOT / "results/fleurs_predictions_baseline.csv")
        out_ft = str(PROJECT_ROOT / "results/fleurs_predictions_finetuned.csv")
        max_samples_args = []
        if args.max_samples is not None:
            max_samples_args = ["--max_samples", str(args.max_samples)]
        # Baseline
        run_module(
            "src.evaluation.evaluate_fleurs",
            [
                "--model_name_or_path",
                args.baseline_model,
                "--language",
                args.language,
                "--device",
                args.device,
                "--max_new_tokens",
                str(args.max_new_tokens),
                "--num_beams",
                str(args.num_beams),
                "--out_csv",
                out_base,
            ]
            + max_samples_args
            + (["--apply_cleanup"] if args.apply_cleanup else [])
        )

        # Fine-tuned
        run_module(
            "src.evaluation.evaluate_fleurs",
            [
                "--model_name_or_path",
                args.finetuned_model_dir,
                "--language",
                args.language,
                "--device",
                args.device,
                "--max_new_tokens",
                str(args.max_new_tokens),
                "--num_beams",
                str(args.num_beams),
                "--out_csv",
                out_ft,
            ]
            + max_samples_args
            + (["--apply_cleanup"] if args.apply_cleanup else [])
        )

        # WER table
        run_module(
            "src.evaluation.compute_wer",
            ["--predictions_csv", out_base, "--label", "baseline_whisper_small"],
        )
        run_module(
            "src.evaluation.compute_wer",
            ["--predictions_csv", out_ft, "--label", "finetuned_whisper_small"],
        )

    elif args.cmd == "analyze":
        err_csv = str(PROJECT_ROOT / "results/error_samples.csv")
        taxonomy_md = str(PROJECT_ROOT / "results/taxonomy_report.md")
        cleanup_md = str(PROJECT_ROOT / "results/cleanup_examples.md")

        run_module(
            "src.error_analysis.sample_errors",
            ["--predictions_csv", args.predictions_csv, "--out_csv", err_csv, "--target_k", str(args.target_k)],
        )
        run_module(
            "src.error_analysis.taxonomy",
            ["--error_samples_csv", err_csv, "--out_report_md", taxonomy_md],
        )
        run_module(
            "src.error_analysis.fixes",
            [
                "--error_samples_csv",
                err_csv,
                "--out_md",
                cleanup_md,
                "--implement_category",
                args.implement_category,
                "--num_examples",
                str(args.cleanup_num_examples),
            ],
        )

        # Assemble a lightweight final report (pointing to generated artifacts).
        final_md = PROJECT_ROOT / "reports" / "final_report.md"
        wer_csv = PROJECT_ROOT / "results" / "wer_results.csv"
        final_text = []
        final_text.append("# Final Report (Q1: Hindi ASR Optimization & Error Analysis)")
        final_text.append("")
        final_text.append("## Artifacts")
        final_text.append(f"- WER table: `{wer_csv}`")
        final_text.append(f"- Error samples: `results/error_samples.csv`")
        final_text.append(f"- Taxonomy: `results/taxonomy_report.md`")
        final_text.append(f"- Fix before/after: `results/cleanup_examples.md`")
        final_text.append("")
        final_text.append("## Taxonomy Report Content")
        final_text.append("")
        final_text.append(read_text(Path(taxonomy_md)))
        final_text.append("")
        final_text.append("## Cleanup Fix Before/After Content")
        final_text.append("")
        final_text.append(read_text(Path(cleanup_md)))
        if wer_csv.exists():
            final_text.append("")
            final_text.append("## WER Results (CSV)")
            final_text.append("")
            final_text.append(read_text(wer_csv))

        final_md.write_text("\n".join(final_text), encoding="utf-8")
        print(f"Wrote final report -> {final_md}")

    elif args.cmd == "run_all":
        # Preprocess
        preprocess_limit_args = []
        if args.limit is not None:
            preprocess_limit_args = ["--limit", str(args.limit)]
        run_module(
            "src.data_ingestion.download_data",
            [
                "--manifest_csv",
                str(PROJECT_ROOT / "data/raw/metadata/FT Data - data.csv"),
                "--language",
                args.language,
            ]
            + preprocess_limit_args,
        )
        run_module(
            "src.data_ingestion.build_dataset",
            [
                "--manifest_csv",
                str(PROJECT_ROOT / "data/raw/metadata/FT Data - data.csv"),
                "--language",
                args.language,
            ]
            + preprocess_limit_args,
        )
        # Train
        train_args = [
            "--train_json",
            str(PROJECT_ROOT / "data/processed/train.json"),
            "--val_json",
            str(PROJECT_ROOT / "data/processed/val.json"),
            "--output_dir",
            str(PROJECT_ROOT / "results/whisper_finetuned"),
            "--num_train_epochs",
            str(args.num_train_epochs),
        ]
        if args.max_steps is not None:
            train_args += ["--max_steps", str(args.max_steps)]
        run_module(
            "src.modeling.train_whisper",
            train_args,
        )
        # Evaluate
        run_module(
            "src.evaluation.evaluate_fleurs",
            [
                "--model_name_or_path",
                "openai/whisper-small",
                "--language",
                args.language,
                "--device",
                args.device,
                "--max_samples",
                str(args.max_samples),
                "--out_csv",
                str(PROJECT_ROOT / "results/fleurs_predictions_baseline.csv"),
            ],
        )
        run_module(
            "src.evaluation.evaluate_fleurs",
            [
                "--model_name_or_path",
                str(PROJECT_ROOT / "results/whisper_finetuned"),
                "--language",
                args.language,
                "--device",
                args.device,
                "--max_samples",
                str(args.max_samples),
                "--out_csv",
                str(PROJECT_ROOT / "results/fleurs_predictions_finetuned.csv"),
            ],
        )
        run_module(
            "src.evaluation.compute_wer",
            ["--predictions_csv", str(PROJECT_ROOT / "results/fleurs_predictions_baseline.csv"), "--label", "baseline_whisper_small"],
        )
        run_module(
            "src.evaluation.compute_wer",
            ["--predictions_csv", str(PROJECT_ROOT / "results/fleurs_predictions_finetuned.csv"), "--label", "finetuned_whisper_small"],
        )
        # Analyze
        run_module(
            "src.error_analysis.sample_errors",
            [
                "--predictions_csv",
                str(PROJECT_ROOT / "results/fleurs_predictions_finetuned.csv"),
                "--out_csv",
                str(PROJECT_ROOT / "results/error_samples.csv"),
                "--target_k",
                "25",
            ],
        )
        run_module(
            "src.error_analysis.taxonomy",
            [
                "--error_samples_csv",
                str(PROJECT_ROOT / "results/error_samples.csv"),
                "--out_report_md",
                str(PROJECT_ROOT / "results/taxonomy_report.md"),
            ],
        )
        run_module(
            "src.error_analysis.fixes",
            [
                "--error_samples_csv",
                str(PROJECT_ROOT / "results/error_samples.csv"),
                "--out_md",
                str(PROJECT_ROOT / "results/cleanup_examples.md"),
                "--implement_category",
                "auto",
            ],
        )

        # Final report quick assembly.
        final_md = PROJECT_ROOT / "reports" / "final_report.md"
        final_text = [
            "# Final Report (Q1: Hindi ASR Optimization & Error Analysis)",
            "",
            "This report was generated by running `python main.py run_all`.",
            "",
            "## WER Results",
            "",
            read_text(PROJECT_ROOT / "results" / "wer_results.csv"),
            "",
            "## Taxonomy",
            "",
            read_text(PROJECT_ROOT / "results" / "taxonomy_report.md"),
            "",
            "## Cleanup Fix Before/After",
            "",
            read_text(PROJECT_ROOT / "results" / "cleanup_examples.md"),
        ]
        final_md.write_text("\n".join(final_text), encoding="utf-8")
        print(f"Wrote final report -> {final_md}")

    else:
        raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
