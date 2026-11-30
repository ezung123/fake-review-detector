# Consolidated Experimental Results (v1, v2, Perplexity, DistilBERT & Stress Tests)

All metrics below are taken directly from saved evaluation artifacts in `ml/reports/` and `data/processed/`.  
Shared preprocessing (`clean_text()` from `ml/src/data/cleaning.py`) was applied to every text in all v2, perplexity, DistilBERT, and production API evaluations.

---

## 1. Dataset & Split Summary

| Split / Dataset | Rows (`N`) | Source Breakdown | Authorship Labels | Deception Labels | Role |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `data/processed/train.csv` | 34,531 | Salminen: 32,324; RAID: 2,207 | `ai`: 17,605; `human`: 16,926 | `unknown`: 34,531 | Authorship training (grouped by `source_id`) |
| `data/processed/val.csv` | 4,365 | Salminen: 4,040; RAID: 325 | `ai`: 2,250; `human`: 2,115 | `unknown`: 4,365 | Model/regime selection only |
| `data/processed/test.csv` | 5,934 | Salminen: 4,041; Ott: 1,596; RAID: 297 | `human`: 3,713; `ai`: 2,221 | `unknown`: 4,338; `deceptive`: 800; `genuine`: 796 | Held-out evaluation (disaggregated by source) |
| `data/processed/ott_deception_5fold.csv` | 1,596 | Ott et al.: 1,596 | `human`: 1,596 | `deceptive`: 800; `genuine`: 796 | 5-fold CV deception + human-only authorship check |
| `data/processed/synthetic_hotel_ai.csv` | 200 | `synthetic_hotel_ai`: 200 | `ai`: 200 | — | Evaluation-only hotel positive control (100 pos / 100 neg) |
| `data/processed/ai_polished_ott.csv` | 200 | Paired Ott subset (20 × 5 folds × 2 labels) | `ai` (rewritten) | `original_deception_label`: 100 deceptive / 100 genuine | Evaluation-only AI-rewrite stress test |
| `data/processed/synthetic_hotel_plain.csv` | 100 | `synthetic_hotel_plain`: 100 | `ai`: 100 | — | Evaluation-only plain-prompt (`"Write a hotel review"`) hotel control |

---

## 2. Cleaning Audit Summary (`ml/reports/cleaning_audit_v2.json`)

| Split | Total Rows | `<br>` HTML Tags (Total) | `<br>` Tags in RAID Human | Chat Preambles (Total) | Chat Preambles in RAID AI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train.csv` | 34,531 | 539 (1.56%) | 539 / 754 (**71.49%**) | 13 (0.04%) | 13 / 1,453 (0.89%) |
| `val.csv` | 4,365 | 73 (1.67%) | 73 / 102 (**71.57%**) | — | — |

> **Impact of Cleaning:** Removing `<br>` HTML tags and LLM chat preambles via `clean_text()` eliminated formatting shortcuts between RAID human reviews (71.5% `<br>`) and RAID AI reviews (0% `<br>`), explaining why v1 `tfidf_svc` RAID Macro F1 dropped from `0.8297` (v1) to `0.7993` (v2) after cleaning.

---

## 3. Authorship Detection Master Comparison (Human vs. AI)

### 3.1 Main Test Sets, Bootstrap 95% CIs & OOD Hotel Controls

| Model | Version / Regime | Salminen Test (N=4,041) Macro F1 [95% CI] | RAID Test (N=297) Macro F1 [95% CI] | Synthetic Hotel AI (N=200) AI Recall % | AI-Polished Ott (N=200) AI Recall % | Synthetic Hotel Plain (N=100) AI Recall % | Ott Held-Out Human (N=1,596) % Flagged AI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `length_only` | v1 | 0.4734 | 0.3280 | — | — | — | — |
| `length_only` | v2 | 0.4733 | 0.3280 | — | — | — | — |
| `stylometric_lr` | v1 | 0.7046 | 0.3384 | — | — | — | — |
| `stylometric_lr` | v2 | 0.7048 [0.6909, 0.7184] | 0.3314 [0.2808, 0.3831] | 0.00% | — | — | 35.34% |
| `tfidf_lr` | v1 | 0.9310 | 0.7838 | — | — | — | — |
| `tfidf_lr` | v2 | 0.9347 [0.9267, 0.9421] | 0.7693 [0.7195, 0.8151] | 0.00% | — | — | 0.38% |
| `tfidf_svc` | v1 | 0.9332 | 0.8297 | — | — | — | — |
| `tfidf_svc` | v2 | 0.9364 [0.9287, 0.9438] | 0.7993 [0.7524, 0.8457] | 2.00% (4/200) | 0.00% (0/200) | — | 0.38% |
| `tfidf_lr balanced_4k` | v1 | 0.9010 | 0.8584 | — | — | — | — |
| `tfidf_lr balanced_4k` | v2 | 0.9136 | 0.8072 | — | — | — | — |
| `stylometric_plus_ppl_lr` | v2 + GPT-2 PPL | 0.8510 [0.8399, 0.8609] | 0.7780 [0.7286, 0.8244] | 8.50% | — | — | 16.10% |
| `tfidf_plus_ppl_lr` | v2 + GPT-2 PPL | 0.9564 [0.9502, 0.9629] | 0.8429 [0.7999, 0.8838] | — | — | — | — |
| `tfidf_plus_ppl_svc` | v2 + GPT-2 PPL | 0.9569 [0.9508, 0.9631] | 0.8462 [0.8045, 0.8875] | 1.00% | — | 9.00% (9/100) | 0.94% |
| `DistilBERT balanced_4k` | v2 (`val.csv` F1=0.9556) | — | 0.8717 | — | — | — | — |
| **`DistilBERT full_train`** | **v2 (`val.csv` F1=0.9713)** | **0.9767 [0.9720, 0.9814]** | **0.8833 [0.8423, 0.9182]** | **0.00% (0/200)** | **0.00% (0/200)** | **2.00% (2/100)** | **2.07% (33/1,596)** |

> **Perplexity Improvement Significance (`perplexity_augmented_v2.json`):** Adding GPT-2 perplexity (`mean_log_prob`, `perplexity`, `std_log_prob`) produced statistically significant improvements outside the baseline 95% bootstrap CIs across all tested pairs: `stylometric_lr` -> `stylometric_plus_ppl_lr` (`+0.1462` Salminen, `+0.4466` RAID), `tfidf_lr` -> `tfidf_plus_ppl_lr` (`+0.0218` Salminen, `+0.0736` RAID), and `tfidf_svc` -> `tfidf_plus_ppl_svc` (`+0.0205` Salminen, `+0.0469` RAID).  
> **Plain-Prompt Hotel Control (`synthetic_hotel_plain_eval_v2.json`):** `DistilBERT full_train` predicted `2 / 100` (`2.0%` AI recall, mean `P(AI) = 0.0282`, median `P(AI) = 0.0004`); `tfidf_plus_ppl_svc` predicted `9 / 100` (`9.0%` AI recall, mean `P(AI) = 0.1751`, median `P(AI) = 0.1194`; GPT-2 mean perplexity `59.89`, median `56.96`).

#### DistilBERT Regime Comparison on RAID (`authorship_distilbert_v2.json`)

| Regime | Split (`N`) | Accuracy | Macro F1 | ROC-AUC | Human F1 (`0`) | AI F1 (`1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_train`** | `val_raid` (`325`) | **0.9323** | **0.9155** | **0.9819** | 0.8778 | 0.9532 |
| `balanced_salminen_4k` | `val_raid` (`325`) | 0.9169 | 0.8944 | 0.9771 | 0.8457 | 0.9432 |
| **`full_train`** | `test_raid` (`297`) | **0.9024** | **0.8833** | **0.9644** | 0.8362 | 0.9305 |
| `balanced_salminen_4k` | `test_raid` (`297`) | 0.8923 | 0.8717 | 0.9640 | 0.8202 | 0.9231 |

### 3.2 Cross-Dataset Transfer (v2, `perplexity_augmented_v2.json`)

| Model | `Salminen -> RAID` (Macro F1) | `RAID -> Salminen` (Macro F1) |
| :--- | :---: | :---: |
| `tfidf_lr` (v2) | 0.3736 | 0.4987 |
| `tfidf_svc` (v2) | 0.3643 | 0.4950 |
| `tfidf_plus_ppl_lr` (v2) | 0.4352 | **0.7767** |
| `tfidf_plus_ppl_svc` (v2) | **0.4841** | 0.7588 |

---

## 4. Deception Detection: 5-Fold CV & Entity-Masking Ablation (Ott et al., N=1,596)

| Model | Variant | 5-Fold CV Mean Macro F1 | Pooled OOF Macro F1 | CV Precision | CV Recall | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `length_only` (v2) | Unmasked | 0.4950 | 0.4951 | — | — | — |
| `stylometric_lr` (v2) | Unmasked | 0.6508 | 0.6509 | — | — | — |
| `tfidf_plus_ppl_svc` (v2) | Unmasked | 0.8866 | 0.8866 | — | — | — |
| `tfidf_lr` (v2) | Unmasked | 0.8941 | 0.8941 | 0.8931 | 0.8963 | 0.9564 |
| `tfidf_lr` (v2) | Name-Masked (30 terms) | 0.8935 | 0.8935 | 0.8991 | 0.8875 | 0.9557 |
| **`tfidf_svc` (v2)** | Unmasked | **0.9028** | **0.9029** | 0.8955 | 0.9138 | — |
| **`tfidf_svc` (v2)** | Name-Masked (30 terms) | **0.8966** | **0.8966** | — | — | — |
| `DistilBERT` (v2) | Unmasked | 0.8837 | 0.8838 | 0.8554 | 0.9275 | 0.9542 |
| `DistilBERT` (v2) | Name-Masked (30 terms) | 0.8819 | 0.8820 | — | — | — |

---

## 5. Paired Originals vs. `ai_polished_ott.csv` Deception Stress Test (N=200)

Evaluated using 5-fold out-of-fold predictions (`master_comparison_v2.json`):

| Model | Paired Originals OOF Macro F1 | AI-Polished Ott OOF Macro F1 | Macro F1 Drop | Label Flip Rate (200) |
| :--- | :---: | :---: | :---: | :---: |
| `tfidf_lr` unmasked (v2) | 0.8849 | 0.8150 | -0.0699 | 13.00% |
| `tfidf_lr` name-masked (v2) | 0.8699 | 0.8350 | -0.0349 | 12.50% |
| `tfidf_svc` unmasked (v2) | 0.9100 | 0.8550 | -0.0550 | 13.50% |
| `tfidf_svc` name-masked (v2) | 0.9000 | 0.8550 | -0.0450 | **11.50%** |
| `DistilBERT` unmasked (v2) | 0.9099 | 0.7877 | -0.1222 | 15.50% |
| `DistilBERT` name-masked (v2) | 0.9000 | 0.7940 | -0.1060 | 15.00% |

---

## 6. Top Features & Error Analysis (5 FP + 5 FN per Task)

### 6.1 Top 10 Features per Class (Classical v2 Models)
- **Authorship (`api/models/authorship_classical_v2.joblib`, `tfidf_svc`)**:
  - **Top 10 AI (`+`)**: `is a` (+3.445), `the only` (+3.180), `will keep` (+2.997), `i will` (+2.985), `and it` (+2.881), `has the` (+2.606), `very good` (+2.491), `but it` (+2.416), `have one` (+2.398), `and the` (+2.383)
  - **Top 10 Human (`-`)**: `to` (-2.808), `for` (-2.626), `and` (-2.552), `but` (-2.241), `in` (-2.193), `with` (-2.174), `it` (-2.090), `on` (-1.987), `no` (-1.961), `my` (-1.956)
- **Deception (`api/models/deception_masked_lr_v2.joblib`, name-masked LR)**:
  - **Top 10 Deceptive (`+`)**: `entity entity` (+3.319), `entity hotel` (+2.457), `my` (+2.097), `entity` (+1.932), `luxury` (+1.758), `i` (+1.647), `when i` (+1.438), `and i` (+1.395), `experience` (+1.313), `my stay` (+1.236)
  - **Top 10 Genuine (`-`)**: `location` (-1.960), `floor` (-1.664), `2` (-1.505), `we` (-1.427), `small` (-1.398), `4` (-1.269), `rate` (-1.253), `on` (-1.252), `great` (-1.184), `3` (-1.150)

### 6.2 Authorship Error Examples (`DistilBERT full_train`, `test.csv`)
- **5 False Positives (`human` predicted `ai`)**:
  1. `salminen` (`P(AI)=0.9491`): `"Bought for my daughter's Barbie collection. She was so thrilled to get this for her birthday."`
  2. `salminen` (`P(AI)=0.9779`): `"Carlos Ruiz Zafn's novel The Shadow of the Wind begins with a trip to the Cemetery of Forgotten Books, a ..."`
  3. `salminen` (`P(AI)=0.9977`): `"very stylish and well-made- the heel is a nice height for work."`
  4. `salminen` (`P(AI)=0.8806`): `"A must read for fans of The Secret Life of Bees and Saving Ceecee Honeycutt!!! A great story of a young g..."`
  5. `salminen` (`P(AI)=0.9997`): `"Great for the girls I'm 36d and bought a small"`
- **5 False Negatives (`ai` predicted `human`)**:
  1. `salminen` (`P(AI)=0.0524`): `"Update - 06/13/2016. Physical internal battery has been replaced and no issues. This is a great product."`
  2. `salminen` (`P(AI)=0.0005`): `"Received product at discount for honest review Waking Up by Kirsten Clare I am a huge fan of both Haus of..."`
  3. `salminen` (`P(AI)=0.4613`): `"Love love this shirt....and received many compliments. It is thick enough to cover my belly button"`
  4. `salminen` (`P(AI)=0.0420`): `"Very cute handbag. i ha ere wearing it for a few days now."`
  5. `salminen` (`P(AI)=0.0007`): `"Have6pair of gloria Vanderbilt. lost weight and broke in."`

### 6.3 Deception Error Examples (`DistilBERT name-masked` OOF, `ott_deception_5fold.csv`)
- **5 False Positives (`genuine` predicted `deceptive`)**:
  1. `P(deceptive)=0.5204`: `"My wife and I came to spend the weekend in downtown Chicago for shopping and we found this Conrad hotel w..."`
  2. `P(deceptive)=0.9632`: `"The Conrad Hotel is a beautiful hotel. Our room was perfect and beautiful in every way. I was very impres..."`
  3. `P(deceptive)=0.6770`: `"We went to Chicago to see an exhibit at the Art Institute and selected the Fairmont because it was so clo..."`
  4. `P(deceptive)=0.9891`: `"I booked a room at the Hyatt through Priceline and was able to get a rate of $45/night! Can't go wrong wi..."`
  5. `P(deceptive)=0.9360`: `"This hotel is the perfect location for downtown Chicago shopping. The only thing is the pool is extremely..."`
- **5 False Negatives (`deceptive` predicted `genuine`)**:
  1. `P(deceptive)=0.0117`: `"My girlfriends and I stayed at the Hyatt in Chicago during a shopping trip to the city in June 2010. We f..."`
  2. `P(deceptive)=0.0220`: `"We stayed here for a weekend trip to Chicago and we will come back and stay here again. It was great plac..."`
  3. `P(deceptive)=0.0885`: `"If you're looking for luxuary, look no more. The Conrad is the best. I was in Chicago on business, and ha..."`
  4. `P(deceptive)=0.4715`: `"We were amazed by this hotel. The first great part is the location. Its so close to some of the great sho..."`
  5. `P(deceptive)=0.2285`: `"My husband and I stayed here for a short get-away weekend and loved it. It is so conveniently located clo..."`

---

## 7. Limitations Observed

1. **Hotel-Domain Authorship Failure (0%–2% AI Recall):** Despite achieving `0.9767` Macro F1 on Salminen (`N=4,041`) and `0.8833` on RAID (`N=297`), `DistilBERT full_train` achieves **0.00% (0/200)** AI recall on `synthetic_hotel_ai.csv`, **0.00% (0/200)** on `ai_polished_ott.csv`, and **2.00% (2/100)** on `synthetic_hotel_plain.csv`. Classical `tfidf_svc` (v2) similarly reaches only **2.00%** on `synthetic_hotel_ai` and **0.00%** on `ai_polished_ott`. Authorship training data is heavily skewed toward Amazon-style and movie reviews (`93.6%` Salminen), so hotel-domain LLM prose shifts out-of-distribution into the human class.
2. **Genuine-to-Deceptive Threshold Flips on AI-Rewritten Text:** Polishing human Ott reviews with an LLM (`ai_polished_ott.csv`) caused **15.0%–15.5%** threshold flips in DistilBERT (`0.9000 -> 0.7940` Macro F1 for name-masked) and **11.5%–13.5%** in TF-IDF models, demonstrating that deception classifiers trained on human text are unstable under LLM paraphrasing.
3. **Length & Surface-Style Confound in AI Rewrites (`ai_polished_ott_audit_v2.json`):** LLM rewrites compressed review length substantially (**`151.63 -> 108.48` mean words**, word ratio mean **`0.778`**, char ratio mean **`0.8486`**, unigram Jaccard mean **`0.288`**), introducing length and lexical homogenization confounds alongside semantic preservation.
4. **Ott et al. Single-Domain & Source-Format Artifacts:** The deception corpus consists solely of 2011 Chicago hotel reviews (TripAdvisor genuine vs. AMT crowdworker deceptive), which introduces first-person narrative vs. spatial/numeric cues (`my`, `i`, `luxury` vs. `floor`, `location`, `2`, `4`), hotel entity leakage (mitigated but not eliminated by 30-term `[ENTITY]` masking), and 256-token truncation in DistilBERT.
5. **Small RAID Test Sample Size & Wide Confidence Intervals:** After `source_id`-grouped splitting, `test.csv` contains only `n=297` RAID rows (including only 95 human reviews), yielding wide 95% bootstrap CIs (e.g., `[0.8423, 0.9182]` for DistilBERT `full_train` vs. `[0.8045, 0.8875]` for `tfidf_plus_ppl_svc`).
6. (a) Salminen's AI text was generated by GPT-2, so scoring it with GPT-2 gives low perplexity by construction; the perplexity gains may partly reflect this, and perplexity did not detect modern LLM hotel reviews (plain-prompt hotel reviews: mean perplexity 59.9 versus 38.1 for human Ott reviews).
7. (b) Two hotel controls (natural-style 0%, plain-prompt 2%) indicate domain shift, not disguise.
8. (c) The deployed authorship model does not use perplexity features.

