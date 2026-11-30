# Master Model Comparison (v2 Classical, Perplexity-Augmented & DistilBERT)

Generated: `2026-11-30T17:22:13.805938` | Cleaning: `clean_text()` | Seed: `42`

## 1. Authorship Detection (Human vs AI)

> **Note:** `Salminen Test` and `RAID Test` report 2-class **Macro F1**. Single-class OOD hotel splits (`Synthetic Hotel AI`, `AI-Polished Ott`, `Ott Held-Out Human`) report **AI Recall %** or **% Flagged AI** because only one ground-truth authorship class exists.

| Model | Salminen Test (N=4,041) [Macro F1] | RAID Test (N=297) [Macro F1] | Synthetic Hotel AI (N=200) [AI Recall %] | AI-Polished Ott (N=200) [AI Recall %] | Ott Held-Out Human (N=1,596) [% Flagged AI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| length_only (v2) | 0.4733 | 0.3280 | — | — | — |
| stylometric_lr (v2) | 0.7048 | 0.3314 | 0.00% | — | 35.34% |
| tfidf_lr (v2) | 0.9347 | 0.7693 | 0.00% | — | 0.38% |
| tfidf_svc (v2) | 0.9364 | 0.7993 | 2.00% | 0.00% | 0.38% |
| tfidf_lr balanced_4k (v2) | 0.9136 | 0.8072 | — | — | — |
| stylometric_plus_ppl_lr (v2) | 0.8510 | 0.7780 | 8.50% | — | 16.10% |
| tfidf_plus_ppl_svc (v2) | 0.9569 | 0.8462 | 1.00% | — | 0.94% |
| DistilBERT full_train (v2) | 0.9767 | 0.8833 | 0.00% | 0.00% | 2.07% |

## 2. Deception Detection (Genuine vs Deceptive, 5-Fold CV on Ott)

| Model | Ott 5-Fold CV Mean (N=1,596) [Macro F1] | Ott Pooled OOF (N=1,596) [Macro F1] | Ott Paired Originals OOF (N=200) [Macro F1] | AI-Polished Ott OOF (N=200) [Macro F1] | Flip Rate (200) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| length_only (v2) | 0.4950 | 0.4951 | — | — | — |
| stylometric_lr (v2) | 0.6508 | 0.6509 | — | — | — |
| tfidf_lr unmasked (v2) | 0.8941 | 0.8941 | 0.8849 | 0.8150 | 13.00% |
| tfidf_lr name-masked (v2) | 0.8935 | 0.8935 | 0.8699 | 0.8350 | 12.50% |
| tfidf_svc unmasked (v2) | 0.9028 | 0.9029 | 0.9100 | 0.8550 | 13.50% |
| tfidf_svc name-masked (v2) | 0.8966 | 0.8966 | 0.9000 | 0.8550 | 11.50% |
| tfidf_plus_ppl_svc (v2) | 0.8866 | 0.8866 | — | — | — |
| DistilBERT unmasked (v2) | 0.8837 | 0.8838 | 0.9099 | 0.7877 | 15.50% |
| DistilBERT name-masked (v2) | 0.8819 | 0.8820 | 0.9000 | 0.7940 | 15.00% |
