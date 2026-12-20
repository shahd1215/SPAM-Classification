"""Compare baseline vs fine-tuned DistilBERT on the SAME test set.

Produces in results/: comparison.md, comparison_metrics.png, confusion_matrices.png,
tradeoff.png, errors.csv. Run AFTER baseline.py and finetune.py.
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import SEED, load_splits

OUT = Path("results")
_, _, test = load_splits()
texts, y = test["text"], np.array(test["label"])

# ---------- predictions ----------
base = joblib.load(OUT / "baseline.joblib")
p_base = base.predict(texts)

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(OUT / "distilbert-spam")
model = AutoModelForSequenceClassification.from_pretrained(OUT / "distilbert-spam").to(device).eval()
preds = []
with torch.no_grad():
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
        preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
p_bert = np.concatenate(preds)


# ---------- metrics + bootstrap confidence intervals ----------
def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary")
    return {"Accuracy": accuracy_score(y, p), "Precision": pr, "Recall": rc, "F1": f1}


def bootstrap_ci(y, p, B=1000):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), (B, len(y)))
    yy, pp = y[idx], p[idx]
    acc = (yy == pp).mean(1)
    tp = ((pp == 1) & (yy == 1)).sum(1)
    fp = ((pp == 1) & (yy == 0)).sum(1)
    fn = ((pp == 0) & (yy == 1)).sum(1)
    f1 = 2 * tp / (2 * tp + fp + fn)
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in {"Accuracy": acc, "F1": f1}.items()}


m_base, m_bert = metrics(y, p_base), metrics(y, p_bert)
ci_base, ci_bert = bootstrap_ci(y, p_base), bootstrap_ci(y, p_bert)

# McNemar exact test: are the two models' errors significantly different?
b = int(((p_base == y) & (p_bert != y)).sum())  # baseline right, bert wrong
c = int(((p_base != y) & (p_bert == y)).sum())  # baseline wrong, bert right
mcnemar_p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0

rb = json.loads((OUT / "baseline.json").read_text())
rt = json.loads((OUT / "distilbert.json").read_text())

# ---------- markdown table ----------
rows = []
for k in ["Accuracy", "Precision", "Recall", "F1"]:
    rows.append(f"| {k} | {m_base[k]*100:.2f}% | {m_bert[k]*100:.2f}% |")
ci_rows = [
    f"| Accuracy 95% CI | [{ci_base['Accuracy'][0]*100:.2f}, {ci_base['Accuracy'][1]*100:.2f}] | "
    f"[{ci_bert['Accuracy'][0]*100:.2f}, {ci_bert['Accuracy'][1]*100:.2f}] |",
    f"| F1 95% CI | [{ci_base['F1'][0]*100:.2f}, {ci_base['F1'][1]*100:.2f}] | "
    f"[{ci_bert['F1'][0]*100:.2f}, {ci_bert['F1'][1]*100:.2f}] |",
]
cm_b, cm_t = confusion_matrix(y, p_base), confusion_matrix(y, p_bert)
speedx = rt["inference_ms_per_email"] / rb["inference_ms_per_email"]
sizex = rt["model_size_mb"] / rb["model_size_mb"]
md = f"""# Baseline vs Fine-tuned DistilBERT (test set, n={len(y)})

| Metric | TF-IDF + LogReg | DistilBERT (fine-tuned) |
|---|---|---|
{chr(10).join(rows)}
{chr(10).join(ci_rows)}
| False positives (ham -> spam) | {cm_b[0,1]} | {cm_t[0,1]} |
| False negatives (spam -> ham) | {cm_b[1,0]} | {cm_t[1,0]} |
| Train time | {rb['train_time_sec']} s | {rt['train_time_sec']} s |
| Inference (ms/email) | {rb['inference_ms_per_email']} | {rt['inference_ms_per_email']} |
| Model size | {rb['model_size_mb']} MB | {rt['model_size_mb']} MB |

- DistilBERT is **{speedx:.0f}x slower** at inference and **{sizex:.0f}x larger**.
- McNemar exact test: baseline-only-correct = {b}, DistilBERT-only-correct = {c}, p = {mcnemar_p:.4f}
  ({'statistically significant' if mcnemar_p < 0.05 else 'NOT statistically significant'} at 0.05).
"""
(OUT / "comparison.md").write_text(md)
print(md)

# ---------- charts ----------
names = ["Baseline\n(TF-IDF+LR)", "DistilBERT\n(fine-tuned)"]
colors = ["#6c8ebf", "#d6794a"]

fig, ax = plt.subplots(figsize=(8, 4.5))
keys = list(m_base)
x = np.arange(len(keys))
ax.bar(x - 0.2, [m_base[k] * 100 for k in keys], 0.4, label="Baseline", color=colors[0])
ax.bar(x + 0.2, [m_bert[k] * 100 for k in keys], 0.4, label="DistilBERT", color=colors[1])
ax.set_xticks(x, keys)
ax.set_ylim(96, 100)
ax.set_ylabel("%")
ax.set_title("Test-set metrics (y-axis zoomed to 96-100%)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "comparison_metrics.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, cm, title in zip(axes, [cm_b, cm_t], ["Baseline", "DistilBERT"]):
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrices.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].bar(names, [rb["inference_ms_per_email"], rt["inference_ms_per_email"]], color=colors)
axes[0].set_yscale("log")
axes[0].set_title("Inference time (ms/email, log scale)")
axes[1].bar(names, [rb["model_size_mb"], rt["model_size_mb"]], color=colors)
axes[1].set_yscale("log")
axes[1].set_title("Model size (MB, log scale)")
fig.tight_layout()
fig.savefig(OUT / "tradeoff.png", dpi=160)

# ---------- error analysis ----------
wrong = (p_base != y) | (p_bert != y)
err = pd.DataFrame({
    "true": y[wrong],
    "baseline_pred": p_base[wrong],
    "distilbert_pred": p_bert[wrong],
    "text": [t[:300].replace("\n", " ") for t, w in zip(texts, wrong) if w],
})
err.to_csv(OUT / "errors.csv", index=False)
print(f"saved {len(err)} misclassified examples to results/errors.csv")
