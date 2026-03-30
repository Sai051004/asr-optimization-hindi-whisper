import argparse
import csv
import json
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm

def fix_url(url: str) -> str:
    """Replace the old joshtalks bucket path with the new upload_goai path."""
    if not url:
        return url
    return url.replace("joshtalks-data-collection/hq_data/hi/", "upload_goai/")

def download_file(url: str, dest_path: Path):
    if dest_path.exists():
        return True
    try:
        response = requests.get(url, stream=True, timeout=15)
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        # print(f"Failed to download {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False

def process_row(row, out_audio_dir: Path, out_transcripts_dir: Path, out_metadata_dir: Path):
    rec_id = row['recording_id']
    audio_url = fix_url(row['rec_url_gcp'])
    transcript_url = fix_url(row['transcription_url_gcp'])
    metadata_url = fix_url(row.get('metadata_url_gcp', ''))

    results = []
    if audio_url:
        audio_path = out_audio_dir / f"{rec_id}.wav"
        results.append(download_file(audio_url, audio_path))
    if transcript_url:
        transcript_path = out_transcripts_dir / f"{rec_id}.json"
        results.append(download_file(transcript_url, transcript_path))
    if metadata_url:
        metadata_path = out_metadata_dir / f"{rec_id}_metadata.json"
        results.append(download_file(metadata_url, metadata_path))
    
    return all(results)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_csv", required=True)
    parser.add_argument("--language", default="hi")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(args.manifest_csv).resolve().parent.parent.parent.parent
    raw_dir = project_root / "data" / "raw"
    audio_dir = raw_dir / "audio"
    transcripts_dir = raw_dir / "transcripts"
    metadata_dir = raw_dir / "metadata"

    audio_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('language') == args.language or not row.get('language'):
                 rows.append(row)

    if args.limit:
        rows = rows[:args.limit]

    print(f"Downloading data for {len(rows)} recordings...")
    success_count = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_row, row, audio_dir, transcripts_dir, metadata_dir): row for row in rows}
        for future in tqdm(as_completed(futures), total=len(futures)):
            if future.result():
                success_count += 1

    print(f"Successfully processed {success_count}/{len(rows)} recordings.")

if __name__ == "__main__":
    main()
