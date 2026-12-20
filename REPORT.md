# Spam Email Classification: TF-IDF Baseline vs. Fine-tuned DistilBERT

**Task:** binary classification of English emails (spam / not spam)
**Dataset:** `SetFit/enron_spam` (Enron emails)
**Hardware:** MacBook Air M2 (Apple MPS GPU), no cloud compute
**Date:** December 2026

---

## 1. Summary

I compared a classical baseline (TF-IDF + Logistic Regression) against a fine-tuned transformer (DistilBERT) on the same data splits and the same held-out test set (2,000 emails).

- DistilBERT is more accurate: **99.25% vs 98.45%** accuracy, **99.26% vs 98.47%** F1.
- The gain is mostly fewer false alarms: legitimate emails wrongly flagged as spam dropped from **23 to 8** (-65%).
- The difference is statistically significant (McNemar exact test, p = 0.0025).
- The cost is large: DistilBERT is about **77x slower** at inference, **28x larger**, and took **~59 minutes** to train versus **9 seconds**.
- Both results are in line with what is published for spam detection on Enron-style data (Section 6).

**Recommendation:** if missing a legitimate email is costly and latency/size are not constrained, use DistilBERT. If the system must be tiny, fast, and interpretable, the baseline gets within 1 point of accuracy and is a defensible choice.

---

## 2. Data

| Split | Size | Source |
|---|---|---|
| Train | 28,544 | 90% of the official train set (random, seed 42) |
| Validation | 3,172 | remaining 10% of the official train set |
| Test | 2,000 | official test set, never used for training or model selection |

The test set contains 992 not-spam and 1,008 spam emails (balanced), so accuracy is a meaningful metric here. Both models used exactly the same splits (shared `data.py`).

---

## 3. Models and training setup

**Baseline: TF-IDF + Logistic Regression**
- Word 1-2-grams, `min_df=2`, up to 200k features, sublinear TF
- Logistic Regression (`max_iter=1000`, `C=4.0`)
- Trained on CPU in 8.9 seconds

**Fine-tuned model: `distilbert-base-uncased`** (67M parameters)
- Learning rate 2e-5, batch size 16, 2 epochs, weight decay 0.01, 6% linear warmup
- Max sequence length 256 tokens (longer emails are truncated)
- Seed 42; trained on the Apple M2 GPU (MPS), 3,568 steps in 58.7 minutes
- Model selection by validation F1 (`load_best_model_at_end`): validation F1 was 99.39% after epoch 1 and 99.27% after epoch 2, so the **epoch-1 checkpoint** is the one evaluated on the test set. The extra epoch did not help, a sign of mild overfitting on an easy task.

---

## 4. Results (test set, n = 2,000)

| Metric | TF-IDF + LogReg | DistilBERT (fine-tuned) |
|---|---|---|
| Accuracy | 98.45% | **99.25%** |
| Precision | 97.75% | **99.21%** |
| Recall | 99.21% | **99.31%** |
| F1 | 98.47% | **99.26%** |
| Accuracy 95% CI (bootstrap) | [97.90, 98.95] | [98.85, 99.60] |
| F1 95% CI (bootstrap) | [97.91, 98.98] | [98.85, 99.60] |
| False positives (ham flagged as spam) | 23 | **8** |
| False negatives (spam missed) | 8 | **7** |
| Train time | **8.9 s** | 3,523 s |
| Inference time per email | **0.18 ms** (CPU) | 14.0 ms (M2 GPU, batch 32) |
| Model size on disk | **9.7 MB** | 268.6 MB |

![Metrics comparison](results/comparison_metrics.png)

![Confusion matrices](results/confusion_matrices.png)

![Speed and size trade-off](results/tradeoff.png)

### Statistical significance

Out of 2,000 test emails, the baseline was right and DistilBERT wrong on **5**, while DistilBERT was right and the baseline wrong on **21**. A McNemar exact test on these discordant pairs gives **p = 0.0025**, so the improvement is unlikely to be chance. The bootstrap confidence intervals overlap slightly, which is expected with a 2,000-email test set (about ±0.5 points), so the size of the gain should be read as "roughly 0.3 to 1.3 points", not exactly 0.8.

### Where the gain comes from

Recall is nearly identical (99.21% vs 99.31%). The improvement is in **precision**: the baseline flags too many legitimate emails (23 false positives), the transformer far fewer (8). For an email filter this matters, since a lost legitimate email usually costs more than a spam message in the inbox.

---

## 5. Trade-off analysis

| | Baseline | DistilBERT | Ratio |
|---|---|---|---|
| Inference per email | 0.18 ms | 14.0 ms | ~77x slower |
| Size | 9.7 MB | 268.6 MB | ~28x larger |
| Training | 9 s on CPU | 59 min on M2 GPU | ~390x longer |
| Interpretability | high (word weights) | low | |

At 14 ms per email, DistilBERT can still process thousands of emails per minute on a laptop, so for a demo or a small service the cost is acceptable. At very high volume or on constrained devices the baseline's efficiency becomes the deciding factor.

Note on timing: the baseline was timed on CPU over the whole test set at once, DistilBERT on the M2 GPU in batches of 32 including tokenization. The numbers show the order of magnitude, not a controlled hardware comparison.

---

## 6. Published benchmarks for context

These numbers come from different papers with different splits, so they are **context, not a ranking**.

| Source | Setting | Reported result |
|---|---|---|
| Sanh et al., 2019 (DistilBERT paper) | GLUE dev set, macro score | BERT-base 77.6, DistilBERT 76.8, ELMo+BiLSTM 68.7. The paper states DistilBERT keeps ~97% of BERT's performance with 40% fewer parameters and ~60% faster inference. On SST-2 (sentiment) it scores 92.7 vs 91.7 for BERT-base. |
| Sahmoud & Mikki, 2022 | BERT on four spam corpora (SMS, Enron, SpamAssassin, Ling-Spam) | 97.83% to 99.28% accuracy depending on corpus |
| `mrm8488/bert-tiny-finetuned-enron-spam-detection` (Hugging Face) | BERT-Tiny on the same `SetFit/enron_spam` data | 98.6% accuracy, 98.61% F1 on its evaluation set |
| Zouak et al., 2025 (BERT-GraphSAGE) | Enron | 98.87% accuracy, 99.81% precision |
| `omarash/sms-spam-distilbert` (Hugging Face) | SMS spam, DistilBERT vs TF-IDF + LogReg | accuracy 99.10% vs 98.65%; spam F1 0.9655 vs 0.9488 |

How our results compare:
- Our DistilBERT (99.25%) is at or slightly above the published BERT-family results on Enron-style data (97.8% to 98.9%), and above the much smaller BERT-Tiny model on the same dataset (98.6%).
- Our baseline (98.45%) is already close to BERT-Tiny, which shows how strong TF-IDF is on this dataset.
- The SMS DistilBERT vs TF-IDF + LogReg comparison on Hugging Face shows the same pattern we found: a consistent but small gain for the transformer.
- GLUE shows DistilBERT is a good general-purpose compression of BERT, so using it here trades very little accuracy for a 40% smaller model than full BERT.

---

## 7. Limitations

1. **Single dataset.** Enron emails are from one company in the early 2000s. Modern spam (phishing, image-heavy, multilingual) is different, so real-world accuracy would likely be lower for both models.
2. **Adversarial robustness not tested.** A 2026 controlled study of the same two model types (TF-IDF + LogReg vs fine-tuned DistilBERT) found both above 98% on clean data but both falling to about 64% under adversarial email manipulation, with almost no difference between them. High clean accuracy should not be read as robustness.
3. **Single training run (seed 42).** No variance across seeds, so the small accuracy difference comes from one run plus the bootstrap intervals.
4. **Test set size.** 2,000 emails gives confidence intervals of roughly ±0.5 points.
5. **Truncation.** Emails were cut at 256 tokens; very long emails lose their tail.
6. **English only.** Neither model handles Arabic or other languages.

---

## 8. Conclusion

Fine-tuning DistilBERT gave a small but statistically significant improvement over a strong TF-IDF baseline, mainly by reducing false positives. The improvement costs about two orders of magnitude in speed and training time and a 28x larger model. Choosing between them is an engineering decision: accuracy and fewer false alarms (DistilBERT) versus speed, size, and interpretability (baseline). A natural next step is testing on a second dataset (e.g. SpamAssassin) and on adversarially modified emails to check how well the gain generalizes.

---

## 9. Reproducibility

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python baseline.py
python finetune.py
python compare.py
python app.py
```

Outputs are written to `results/`.

---

## 10. References

- Sanh, Debut, Chaumond, Wolf (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* https://arxiv.org/abs/1910.01108
- Sahmoud, Mikki (2022). *Spam Detection Using BERT.* https://arxiv.org/abs/2206.02443
- `mrm8488/bert-tiny-finetuned-enron-spam-detection`, Hugging Face. https://huggingface.co/mrm8488/bert-tiny-finetuned-enron-spam-detection
- Zouak, El Beqqali, Riffi (2025). *BERT-GraphSAGE: hybrid approach to spam detection.* Journal of Big Data. https://doi.org/10.1186/s40537-025-01176-9
- `omarash/sms-spam-distilbert`, Hugging Face. https://huggingface.co/omarash/sms-spam-distilbert
- Ahmed, Pourmoafi. *Adversarial Robustness of Phishing Email Detection: A Comparative Study of TF-IDF + Logistic Regression and Fine-Tuned DistilBERT.* https://arxiv.org/pdf/2607.18429
- Dataset: `SetFit/enron_spam`, Hugging Face. https://huggingface.co/datasets/SetFit/enron_spam
