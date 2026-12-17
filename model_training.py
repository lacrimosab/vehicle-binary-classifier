import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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

train = df[df["user"].isin(train_users)]
val = df[df["user"].isin(val_users)]

y_train = train["class"]
y_val = val["class"]

rms = ["rms_mean", "rms_std"]

zcr = ["zcr_mean", "zcr_std"]

periodicity = [
    "periodicity_mean",
    "periodicity_std"
]

low_ratio = [
    "low_ratio_mean",
    "low_ratio_std"
]

mfcc = [
    column for column in df.columns
    if column.startswith("mfcc_")
]

feature_sets = {
    "Time-domain": rms + zcr,
    "Periodicity": periodicity,
    "Low-frequency ratio": low_ratio,
    "MFCC": mfcc,
    "Without MFCC": rms + zcr + periodicity + low_ratio,
    "All features": rms + zcr + periodicity + low_ratio + mfcc
}

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1,
        gamma="scale"
    )
}

results = []


baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(train[rms], y_train)
predictions = baseline.predict(val[rms])

print("Baseline accuracy:",
      accuracy_score(y_val, predictions))

print("Baseline macro F1:",
      f1_score(y_val, predictions, average="macro"))

for feature_name, columns in feature_sets.items():

    X_train = train[columns]
    X_val = val[columns]

    for model_name, classifier in models.items():

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", classifier)
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        results.append({
            "model": model_name,
            "features": feature_name,
            "dimensions": len(columns),

            "accuracy": accuracy_score(
                y_val, predictions
            ),

            "precision": precision_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            ),

            "recall": recall_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            ),

            "f1": f1_score(
                y_val, predictions,
                average="macro"
            )
        })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "f1", ascending=False
)

print("\nValidation results:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "model_comparison.csv",
    index=False
)