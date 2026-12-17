from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

df = pd.read_csv("features.csv")
predictions = pd.read_csv("test_predictions.csv")

train_users = [
    "student1_data",
    "student2_data",
    "student4_data",
    "student5_data",
    "student7_data",
    "student8_data",
    "student9_data",
    "student10_data",
    "student11_data",
    "student12_data"
]

train = df[df["user"].isin(train_users)]
test = df[df["user"] == "my_data"]

test = test.merge(
    predictions[["path", "prediction"]],
    on="path",
    validate="one_to_one"
)

train_cars = train[train["class"] == "cars"]
train_buses = train[train["class"] == "buses"]

correct_buses = test[
    (test["class"] == "buses") &
    (test["prediction"] == "buses")
]

incorrect_buses = test[
    (test["class"] == "buses") &
    (test["prediction"] == "cars")
]

print("Correctly classified buses:", len(correct_buses))
print("Incorrectly classified buses:", len(incorrect_buses))

columns = [
    "rms_mean",
    "zcr_mean",
    "periodicity_mean",
    "low_ratio_mean"
]

statistics = pd.DataFrame({
    "Training cars": train_cars[columns].mean(),
    "Training buses": train_buses[columns].mean(),
    "Correct buses": correct_buses[columns].mean(),
    "Incorrect buses": incorrect_buses[columns].mean()
})

print("\nAcoustic feature comparison:")
print(statistics.round(4))

statistics.to_csv("error_statistics.csv")

Path("figures").mkdir(exist_ok=True)


mfcc_columns = [f"mfcc_{i+1}_mean" for i in range(13)]

car_mfcc = train_cars[mfcc_columns].mean()
bus_mfcc = train_buses[mfcc_columns].mean()
correct_mfcc = correct_buses[mfcc_columns].mean()
incorrect_mfcc = incorrect_buses[mfcc_columns].mean()

plt.figure(figsize=(10, 5))

plt.plot(range(2, 13), car_mfcc.iloc[2:],
         marker="o", label="Training cars")

plt.plot(range(2, 13), bus_mfcc.iloc[2:],
         marker="o", label="Training buses")

plt.plot(range(2, 13), correct_mfcc.iloc[2:],
         marker="s", linestyle="--", label="Correct buses")

plt.plot(range(2, 13), incorrect_mfcc.iloc[2:],
         marker="s", linestyle="--", label="Incorrect buses")

plt.xlabel("MFCC coefficient index")
plt.ylabel("Mean coefficient value")
plt.title("MFCC profiles of correctly and incorrectly classified buses")
plt.xticks(range(2, 13))
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/mfcc_error_analysis.png", dpi=300)
plt.show()

correct_path = correct_buses.sort_values("path").iloc[0]["path"]
incorrect_path = incorrect_buses.sort_values("path").iloc[0]["path"]

print("\nCorrectly classified example:", correct_path)
print("Incorrectly classified example:", incorrect_path)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

examples = [
    (correct_path, "Correctly classified bus"),
    (incorrect_path, "Incorrectly classified bus")
]

for i in range(2):
    path, title = examples[i]

    s, sr = librosa.load(path, sr=22050, mono=True)

    target_length = 5 * sr
    start = max(0, (len(s) - target_length) // 2)
    s = s[start:start + target_length]

    spectrum = librosa.stft(s, n_fft=1024, hop_length=256)
    magnitude = np.abs(spectrum)


    spectrum_db = librosa.amplitude_to_db(
        magnitude, ref=np.max
    )

    img = librosa.display.specshow(
        spectrum_db,
        sr=sr,
        hop_length=256,
        x_axis="time",
        y_axis="log",
        vmin=-80,
        vmax=0,
        ax=axes[i]
    )

    axes[i].set_title(title)
    axes[i].set_xlabel("Time (s)")
    axes[i].set_ylabel("Frequency (Hz)")

fig.colorbar(img, ax=axes, format="%+2.0f dB")

plt.savefig(
    "figures/spectrogram_error_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()