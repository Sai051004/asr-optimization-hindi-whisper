import argparse
import os
import torch
import librosa
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # input_features are already extracted by the dataset map
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Process labels
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", required=True)
    parser.add_argument("--val_json", required=True)
    parser.add_argument("--model_name_or_path", default="openai/whisper-small")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data_files = {
        "train": args.train_json,
        "validation": args.val_json,
    }
    dataset = load_dataset("json", data_files=data_files)
    
    processor = WhisperProcessor.from_pretrained(args.model_name_or_path, language="Hindi", task="transcribe")
    
    import librosa
    def prepare_dataset(batch):
        audio_path = batch["audio"]
        try:
            audio_array, sr = librosa.load(audio_path, sr=16000)
            
            # MANDATORY VALIDATIONS
            if sr != 16000:
                raise ValueError(f"SR mismatch: {sr}")
            if audio_array.ndim > 1:
                raise ValueError(f"Audio not mono! shape: {audio_array.shape}")
            if str(audio_array.dtype) != "float32":
                raise ValueError(f"Dtype mismatch: {audio_array.dtype}")
                
            print(f"Validated {audio_path} | shape:{audio_array.shape} | dtype:{audio_array.dtype}")
            
            batch["input_features"] = processor.feature_extractor(audio_array, sampling_rate=16000).input_features[0]
            batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            batch["input_features"] = None
            batch["labels"] = None
        return batch

    dataset = dataset.map(prepare_dataset, remove_columns=["id", "sentence", "audio"], num_proc=1)
    dataset = dataset.filter(lambda x: x["input_features"] is not None)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    model = WhisperForConditionalGeneration.from_pretrained(args.model_name_or_path)
    model.config.forced_decoder_ids = None
    if hasattr(model.config, "suppress_tokens"):
        model.config.suppress_tokens = None

    from transformers import GenerationConfig
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.suppress_tokens = []

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        use_cpu=True,
        fp16=False,
        bf16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        warmup_steps=50,
        max_steps=100,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="no",
        per_device_eval_batch_size=1,
        predict_with_generate=True,
        generation_max_length=225,
        save_strategy="no",
        save_total_limit=1,
        logging_steps=25,
        report_to="none",
        load_best_model_at_end=False,
        remove_unused_columns=False,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    import evaluate
    metric = evaluate.load("wer")
    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    class DebugSafeTrainer(Seq2SeqTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            try:
                return super().compute_loss(model, inputs, return_outputs, **kwargs)
            except Exception as e:
                import traceback
                print("\n[CRITICAL ERROR] Model Forward Pass Crashed!")
                traceback.print_exc()
                print("Input Shapes Block:")
                for k, v in inputs.items():
                    print(f"  {k}: {v.shape if hasattr(v, 'shape') else type(v)}")
                raise e

    import json
    from transformers import TrainerCallback

    class MetricsLoggingCallback(TrainerCallback):
        def __init__(self, log_fp):
            self.log_fp = log_fp
            # Initialize empty array log on boot
            with open(self.log_fp, "w") as f:
                json.dump([], f)
                
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                # Add calculated "Accuracy" mapping for the user's report
                if "eval_wer" in logs:
                    logs["eval_accuracy"] = max(0.0, 100.0 - logs["eval_wer"])
                if "loss" in logs and "learning_rate" in logs:
                    logs["step"] = state.global_step
                    
                print(f"[METRIC LOG] -> {logs}")
                
                # Append to single reporting file
                try:
                    with open(self.log_fp, "r") as f:
                        data = json.load(f)
                    data.append(logs)
                    with open(self.log_fp, "w") as f:
                        json.dump(data, f, indent=4)
                except Exception as e:
                    print(f"Log Error: {e}")

    metrics_log_path = os.path.join(args.output_dir, "..", "training_metrics.json")
    
    trainer = DebugSafeTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
        callbacks=[MetricsLoggingCallback(metrics_log_path)],
    )

    trainer.train()
    model.save_pretrained(args.output_dir, safe_serialization=False)
    processor.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()
