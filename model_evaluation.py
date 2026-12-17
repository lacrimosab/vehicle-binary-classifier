from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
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

train = df[df["user"].isin(train_users)]
test = df[df["user"] == "my_data"]

# MFCC features
mfcc = [
    column for column in df.columns
    if column.startswith("mfcc_")
]

X_train = train[mfcc]
y_train = train["class"]

X_test = test[mfcc]
y_test = test["class"]

assert len(train) == 232
assert len(test) == 58
assert len(mfcc) == 26

# Selected classifier
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="rbf", C=1, gamma="scale"))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, average="macro", zero_division=0
)

recall = recall_score(
    y_test, predictions, average="macro", zero_division=0
)

f1 = f1_score(y_test, predictions, average="macro")

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro precision: {precision:.4f}")
print(f"Macro recall: {recall:.4f}")
print(f"Macro F1: {f1:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test, predictions, zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test, predictions, labels=["cars", "buses"]
)

print("\nConfusion matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cars", "Buses"]
)

display.plot(cmap="Blues", colorbar=False)
plt.title("Test set confusion matrix")

Path("figures").mkdir(exist_ok=True)

plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=300)

# Save predictions
results = test[["path", "class"]].copy()

results["prediction"] = predictions
results["correct"] = results["class"] == results["prediction"]

results.to_csv("test_predictions.csv", index=False)

print("\nMisclassified recordings:")
print(results[results["correct"] == False])

# Save final classifier and scaler
joblib.dump(model, "trained_model.joblib")

plt.show()