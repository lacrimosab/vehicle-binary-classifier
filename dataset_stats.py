from pathlib import Path
import soundfile as sf
import pandas as pd

records = []

for file in Path("processed_data").rglob("*.wav"):
    info = sf.info(file)

    records.append({
        "path": str(file),
        "user": file.parent.parent.name,
        "class": file.parent.name,
        "duration": info.duration,
        "sample_rate": info.samplerate
    })

df = pd.DataFrame(records)

print(df.groupby(["user", "class"]).size())
print(df["duration"].describe())

print("\nrecordings outside the range of 5-7 seconds:")
print(df[(df["duration"] < 5) | (df["duration"] > 7)])

df.to_csv("metadata.csv", index=False)