"""Fine-tune DistilBERT for spam detection and evaluate on the same test set as the baseline.

Usage:
    python finetune.py --subset 2000 --epochs 1   # quick smoke test (~1-2 min)
    python finetune.py                            # full run (2 epochs)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data import SEED, load_splits

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_length", type=int, default=256)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--subset", type=int, default=0, help="use only N training examples (smoke test)")
args = parser.parse_args()

set_seed(SEED)
OUT = Path("results")
OUT.mkdir(exist_ok=True)
SAVE_DIR = OUT / "distilbert-spam"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

train, val, test = load_splits()
if args.subset:
    train = train.shuffle(seed=SEED).select(range(args.subset))
    val = val.select(range(min(500, len(val))))

tok = AutoTokenizer.from_pretrained(args.model)


def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=args.max_length)


def prep(ds):
    ds = ds.map(tokenize, batched=True)
    ds = ds.rename_column("label", "labels")
    return ds.select_columns(["input_ids", "attention_mask", "labels"])


train_t, val_t = prep(train), prep(val)

model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=2, id2label={0: "ham", 1: "spam"}, label2id={"ham": 0, "spam": 1}
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1}


training_args = TrainingArguments(
    output_dir=str(OUT / "checkpoints"),
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=64,
    learning_rate=args.lr,
    weight_decay=0.01,
    warmup_steps=int(0.06 * (-(-len(train_t) // args.batch_size)) * args.epochs),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    logging_steps=50,
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_t,
    eval_dataset=val_t,
    processing_class=tok,
    data_collator=DataCollatorWithPadding(tok),
    compute_metrics=compute_metrics,
)

t0 = time.time()
trainer.train()
train_time = time.time() - t0

trainer.save_model(str(SAVE_DIR))
tok.save_pretrained(str(SAVE_DIR))

# ---- Final evaluation on the untouched test set (same one the baseline used) ----
model = trainer.model.to(device).eval()
texts, labels = test["text"], np.array(test["label"])


def predict(texts, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], truncation=True, max_length=args.max_length,
                      padding=True, return_tensors="pt").to(device)
            out.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


predict(texts[:64])  # warm-up so timing isn't skewed by first-run overhead
if device == "mps":
    torch.mps.synchronize()
t0 = time.time()
preds = predict(texts)
if device == "mps":
    torch.mps.synchronize()
infer_total = time.time() - t0

p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
size_mb = sum(f.stat().st_size for f in SAVE_DIR.glob("*") if f.is_file()) / 1e6
n_params = sum(x.numel() for x in model.parameters()) / 1e6

results = {
    "model": args.model + " (fine-tuned)",
    "test_accuracy": round(float(accuracy_score(labels, preds)), 4),
    "precision": round(float(p), 4),
    "recall": round(float(r), 4),
    "f1": round(float(f1), 4),
    "confusion_matrix [[TN, FP],[FN, TP]]": confusion_matrix(labels, preds).tolist(),
    "train_time_sec": round(train_time, 1),
    "inference_ms_per_email": round(infer_total / len(texts) * 1000, 3),
    "model_size_mb": round(size_mb, 1),
    "parameters_millions": round(n_params, 1),
    "device": device,
    "epochs": args.epochs,
    "max_length": args.max_length,
    "train_examples": len(train),
}
name = "distilbert_smoke.json" if args.subset else "distilbert.json"
(OUT / name).write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
