"""Gradio demo: paste an email, see Spam / Not Spam from both models side by side."""
from pathlib import Path

import gradio as gr
import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OUT = Path("results")
device = "mps" if torch.backends.mps.is_available() else "cpu"

baseline = joblib.load(OUT / "baseline.joblib")
tok = AutoTokenizer.from_pretrained(OUT / "distilbert-spam")
bert = AutoModelForSequenceClassification.from_pretrained(OUT / "distilbert-spam").to(device).eval()


def classify(text: str):
    if not text or not text.strip():
        return {}, {}
    # Baseline
    pb = baseline.predict_proba([text])[0]
    base_out = {"Not Spam": float(pb[0]), "Spam": float(pb[1])}
    # DistilBERT
    enc = tok(text, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(bert(**enc).logits, dim=-1)[0].cpu().tolist()
    bert_out = {"Not Spam": probs[0], "Spam": probs[1]}
    return bert_out, base_out


examples = [
    ["Congratulations! You have been selected to receive a FREE $1000 gift card. Click here now to claim your prize before it expires!!!"],
    ["Hi Sarah, attached are the meeting notes from yesterday. Let me know if you want to move the review to Thursday afternoon."],
    ["Get cheap meds online, no prescription needed. Viagra, Cialis at 80% off. Order today and receive free shipping."],
    ["Reminder: the project deadline is next Friday. Please send me your section of the report by Wednesday so I can merge everything."],
]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=10, label="Email text", placeholder="Paste an email here..."),
    outputs=[
        gr.Label(label="DistilBERT (fine-tuned)", num_top_classes=2),
        gr.Label(label="Baseline (TF-IDF + Logistic Regression)", num_top_classes=2),
    ],
    examples=examples,
    title="Spam Email Classifier",
    description="Fine-tuned DistilBERT vs. a TF-IDF + Logistic Regression baseline, trained on the Enron spam dataset (English).",
)

if __name__ == "__main__":
    demo.launch()
