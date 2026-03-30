import argparse
import csv
import json
import random
from pathlib import Path
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_csv", required=True)
    parser.add_argument("--language", default="hi")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(args.manifest_csv).resolve().parent.parent.parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    audio_dir = raw_dir / "audio"
    transcripts_dir = raw_dir / "transcripts"

    dataset_entries = []
    
    with open(args.manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if args.language:
            rows = [r for r in rows if r.get('language') == args.language]
        if args.limit:
            rows = rows[:args.limit]

        for row in tqdm(rows, desc="Building dataset"):
            rec_id = row['recording_id']
            audio_path = audio_dir / f"{rec_id}.wav"
            transcript_path = transcripts_dir / f"{rec_id}.json"

            if not audio_path.exists() or not transcript_path.exists():
                continue

            import wave
            import struct
            try:
                with open(transcript_path, "r", encoding="utf-8") as tf:
                    t_data = json.load(tf)
                
                # Physical chunk extraction using wave module to avoid librosa loading segfaults later
                chunks_dir = processed_dir / "chunks"
                chunks_dir.mkdir(parents=True, exist_ok=True)

                if isinstance(t_data, list):
                    with wave.open(str(audio_path), 'rb') as orig_wav:
                        framerate = orig_wav.getframerate()
                        channels = orig_wav.getnchannels()
                        sampwidth = orig_wav.getsampwidth()
                        
                        for i, segment in enumerate(t_data):
                            start = segment.get("start", 0)
                            end = segment.get("end", 0)
                            text = segment.get("text", "").strip()
                            
                            if not text or end <= start:
                                continue
                            
                            chunk_path = chunks_dir / f"{rec_id}_{i}.wav"
                            
                            # Extract physical chunk frames
                            orig_wav.setpos(int(start * framerate))
                            frames = orig_wav.readframes(int((end - start) * framerate))
                            
                            with wave.open(str(chunk_path), 'wb') as chunk_wav:
                                chunk_wav.setnchannels(channels)
                                chunk_wav.setsampwidth(sampwidth)
                                chunk_wav.setframerate(framerate)
                                chunk_wav.writeframes(frames)
                                
                            dataset_entries.append({
                                "id": f"{rec_id}_{i}",
                                "audio": str(chunk_path.absolute()), # New column targeting chunk directly
                                "sentence": text
                            })
            except Exception as e:
                print(f"Error processing {rec_id}: {e}")

    random.seed(42)
    random.shuffle(dataset_entries)

    n_total = len(dataset_entries)
    n_val = max(1, int(n_total * 0.1))
    
    val_set = dataset_entries[:n_val]
    train_set = dataset_entries[n_val:]

    with open(processed_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_set, f, ensure_ascii=False, indent=2)

    with open(processed_dir / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_set, f, ensure_ascii=False, indent=2)

    print(f"Built dataset: {len(train_set)} train, {len(val_set)} val.")

if __name__ == "__main__":
    main()
