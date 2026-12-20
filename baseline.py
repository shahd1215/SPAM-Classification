"""Baseline: TF-IDF + Logistic Regression. Saves metrics to results/baseline.json."""
import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from data import SEED, load_splits

OUT = Path("results")
OUT.mkdir(exist_ok=True)

train, val, test = load_splits()

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=SEED)),
])

t0 = time.time()
model.fit(train["text"], train["label"])
train_time = time.time() - t0

# Validation (for sanity / tuning), then final numbers on the untouched test set
val_acc = accuracy_score(val["label"], model.predict(val["text"]))

t0 = time.time()
preds = model.predict(test["text"])
infer_total = time.time() - t0

p, r, f1, _ = precision_recall_fscore_support(test["label"], preds, average="binary")
cm = confusion_matrix(test["label"], preds).tolist()

joblib.dump(model, OUT / "baseline.joblib")
size_mb = (OUT / "baseline.joblib").stat().st_size / 1e6

results = {
    "model": "TF-IDF + LogisticRegression",
    "val_accuracy": round(val_acc, 4),
    "test_accuracy": round(accuracy_score(test["label"], preds), 4),
    "precision": round(p, 4),
    "recall": round(r, 4),
    "f1": round(f1, 4),
    "confusion_matrix [[TN, FP],[FN, TP]]": cm,
    "train_time_sec": round(train_time, 1),
    "inference_ms_per_email": round(infer_total / len(test) * 1000, 3),
    "model_size_mb": round(size_mb, 1),
}
(OUT / "baseline.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
