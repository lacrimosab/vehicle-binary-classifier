from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("features.csv")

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

val_users = ["student3_data", "student6_data"]
test_users = ["my_data"]

train = df[df["user"].isin(train_users)]
val = df[df["user"].isin(val_users)]
test = df[df["user"].isin(test_users)]

print("Training set:", len(train))
print(train["class"].value_counts())

print("\nValidation set:", len(val))
print(val["class"].value_counts())

print("\nTest set:", len(test))
print(test["class"].value_counts())

cars = train[train["class"] == "cars"]
buses = train[train["class"] == "buses"]

selected_features = {
    "rms_mean": ("RMS", "Normalized amplitude"),
    "zcr_mean": ("Zero-crossing rate", "Crossings per sample"),
    "periodicity_mean": ("Periodicity", "Normalized autocorrelation"),
    "low_ratio_mean": ("Low-frequency energy ratio", "Ratio"),
    "mfcc_1_mean": ("MFCC 0", "Coefficient value")
}

results = []

for feature in selected_features:
    car_mean = cars[feature].mean()
    bus_mean = buses[feature].mean()

    car_std = cars[feature].std()
    bus_std = buses[feature].std()

    pooled_std = np.sqrt(
        ((len(cars) - 1) * car_std**2 +
         (len(buses) - 1) * bus_std**2) /
        (len(cars) + len(buses) - 2)
    )

    d = (car_mean - bus_mean) / pooled_std if pooled_std > 0 else np.nan

    results.append({
        "feature": feature,
        "car_mean": car_mean,
        "car_std": car_std,
        "bus_mean": bus_mean,
        "bus_std": bus_std,
        "cohens_d": d
    })

statistics = pd.DataFrame(results)

print("\nFeature statistics:")
print(statistics.round(4).to_string(index=False))

statistics.to_csv("feature_statistics.csv", index=False)

Path("figures").mkdir(exist_ok=True)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, (feature, (title, ylabel)) in zip(
    axes.flatten(), selected_features.items()
):
    ax.boxplot([
        cars[feature],
        buses[feature]
    ])

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Cars", "Buses"])

    ax.set_title(title)
    ax.set_xlabel("Vehicle class")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)

axes.flatten()[-1].set_visible(False)
plt.tight_layout()
plt.savefig("figures/feature_distributions.png", dpi=300)
plt.show()

mfcc_columns = [f"mfcc_{i+1}_mean" for i in range(13)]

car_mfcc = cars[mfcc_columns].mean()
bus_mfcc = buses[mfcc_columns].mean()

plt.figure(figsize=(10, 5))

plt.plot(range(2, 13), car_mfcc.iloc[2:], marker="o", label="Cars")
plt.plot(range(2, 13), bus_mfcc.iloc[2:], marker="o", label="Buses")

plt.xlabel("MFCC coefficient index")
plt.ylabel("Mean coefficient value")
plt.title("Average MFCC profiles of cars and buses")
plt.xticks(range(2, 13))
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/mfcc_comparison.png", dpi=300)
plt.show()