from pathlib import Path
import subprocess

DATA_DIR = Path("data")
OUTPUT_DIR = Path("processed_data")

for file in DATA_DIR.rglob("*"):
    if file.suffix.lower() not in [".m4a", ".wav", ".mp3"]:
        continue

    relative_path = file.relative_to(DATA_DIR)
    output = OUTPUT_DIR / relative_path.with_suffix(".wav")

    output.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", str(file),
        "-ac", "1",
        "-ar", "22050",
        "-c:a", "pcm_s16le",
        str(output)
    ], check=True)

    print(f"Converted: {file}")