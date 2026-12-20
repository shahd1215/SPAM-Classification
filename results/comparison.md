# Baseline vs Fine-tuned DistilBERT (test set, n=2000)

| Metric | TF-IDF + LogReg | DistilBERT (fine-tuned) |
|---|---|---|
| Accuracy | 98.45% | 99.25% |
| Precision | 97.75% | 99.21% |
| Recall | 99.21% | 99.31% |
| F1 | 98.47% | 99.26% |
| Accuracy 95% CI | [97.90, 98.95] | [98.85, 99.60] |
| F1 95% CI | [97.91, 98.98] | [98.85, 99.60] |
| False positives (ham -> spam) | 23 | 8 |
| False negatives (spam -> ham) | 8 | 7 |
| Train time | 8.9 s | 3523.1 s |
| Inference (ms/email) | 0.182 | 13.995 |
| Model size | 9.7 MB | 268.6 MB |

- DistilBERT is **77x slower** at inference and **28x larger**.
- McNemar exact test: baseline-only-correct = 5, DistilBERT-only-correct = 21, p = 0.0025
  (statistically significant at 0.05).
