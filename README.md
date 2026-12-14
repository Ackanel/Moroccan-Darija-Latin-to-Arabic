# Darija Latin-to-Arabic Back-Transliteration (ByT5)

**Author:** Avery Kanel

## Motivation
Moroccan Arabic (Darija) is a low-resource, North African, Arabic dialect that faces a number of novel issues in the NLP world. Among them is the fact that Darija uses two alphabets (both Latin and Arabic), sometimes intra-sententially, to express the same words, and that both alphabets suffer from non-standardized spelling. For example, the French loanword, *sac* can be written as `sac`, `sak`, `sack`, 'ساك', or 'صاك'

While both the Latin and Arabic scripts have some level of non-standardized spelling, the Latin script tends to have more. For example, the Darija word "I want" can be written many different ways in Latin: `bghit`, `bght`, `bgheet`, `bgt`, but is almost always written as `بغيت` in Arabic. That is one of the reasons why many Maghreebi NLP algorithms tend to perform better on Arabic scripts than their Latin counterparts. Additionally, some Darija NLP models are only trained to recognize Arabic text.

For this reason, I wanted to train a model that could transliterate Darija, written in Latin, into Darija written in Arabic. My original rationale was that if we can create a model that has a certain level of accuracy in transliteration, we would be able to 'create' more data for other Darija models to be trained on. For a dialect whose largest public dataset I could find contained only forty thousand entries, this could help alleviate one of the dialect's most severe bottlenecks: scarcity of data.

---

## Architecture and Design Choices
* **Dataset:** For the task at hand, the `darija-open-dataset` (DOD) was by far the best and largest dataset I could find (`sentences.csv`, plus the `syntactic categories` and `semantic categories` folders). The transliterations between Latin and Arabic were all reasonable (or at least the ones I manually verified, around one hundred), and while the translations into English were not so great, they weren't being used and could be safely tossed out.
* **Model (`google/byt5-small`):** The ByT5 model was chosen because it skips tokenization and converts characters directly into UTF-8 encoded bytes, which works well with noisy data and nullifies the risk of out-of-vocabulary issues. The small version of ByT5 was chosen over larger models because the pattern we're looking to learn is relatively shallow (mostly simple character mapping, with no deeper semantic meaning) and a larger model would take longer to train.
* **Optimization & Hyperparameters:**
  * **AdamW & Gradient Accumulation:** The AdamW optimizer was chosen over Adam because it decouples weight decay from momentum, generalizing better with low-resource datasets. Gradient accumulation was implemented in `optimize` to smooth out convergence for a training run with a small number of epochs.
  * **Compute & Runtime Constraints:** Batch size, maximum sequence length (`256` bytes), and `float16` precision during generation were set to avoid out-of-memory errors. Because `generate()` took around twenty-five minutes to process five hundred entries, validation and test splits were set to ~700 entries each.
* **Metrics:** Sentence-level accuracy and Character Error Rate (CER), implemented via minimum edit distance (`levenshtein_distance` based on the pseudo-code in Jurafsky's *Speech and Language Processing*).
* **Post-Processing (`dictionary_auto_correct`):** To test whether a 'dumb' single-character auto-correct against a set of validated Arabic Darija words could improve metrics, predictions were compared word-by-word using Levenshtein distance (`threshold` $t$ and `min_length` $m$) against both the ~4,000-word DOD syntactic/semantic set and an augmented ~44,000-word set combining DOD categories with all Arabic words from the training split.

---

## Results
The zero-shot model behaved as predicted: horribly—its sentence-level accuracy was zero percent and its character error rate was higher than one. The fine-tuned model without auto-correct behaved the best out of all possible versions, with a character error rate of ~4.6% and perfectly transliterating almost half of the sentences.

| Evaluation Version | Character Error Rate | Accuracy |
| :--- | :---: | :---: |
| Zero-Shot | 1.45867 | 0 |
| **Fine-Tuned, No Auto-Correct** | **0.045652** | **0.49375** |
| Auto-Correct (`t=1`, `m=1`) | 0.12254 | 0.086413 |
| Auto-Correct (`t=3`, `m=1`) | 0.23657 | 0.098641 |
| Auto-Correct (`t=1`, `m=3`) | 0.11435 | 0.023913 |
| Auto-Correct (`t=3`, `m=3`) | 0.22837 | 0.023913 |
| Augmented Auto-Correct (`t=1`, `m=1`) | 0.061034 | 0.38832 |
| Augmented Auto-Correct (`t=3`, `m=1`) | 0.070716 | 0.38832 |
| Augmented Auto-Correct (`t=1`, `m=3`) | 0.060918 | 0.35707 |
| Augmented Auto-Correct (`t=3`, `m=3`) | 0.070600 | 0.35707 |

*(Threshold = $t$, Minimum Length = $m$)*

---

## Directory Structure
```text
.gitignore
DarijaLatinToArabic.ipynb
README.md
requirements.txt
result_charts/
├── validation_p1.png
├── validation_p2.png
└── test_p1.png
```

## Versions & Runtime
* **Environment:** Python `3.12.0`, `torch==2.10.0`, `transformers==5.0.0`, `datasets==4.0.0`, `pandas==2.2.2`, `wandb==0.25.1`, `requests==2.32.4`
* **Training:** Training the model with validation checks every epoch for five epochs took around four hours (T4 GPU).
* **Testing:** Each test took approximately twenty minutes to complete (around three hours total for all nine tests).

## External Material
* **Trained Model Weights:** [Google Drive Checkpoint (`darija_byt5_model_five_epochs_final.pth`)](https://drive.google.com/file/d/1Z29n-1xvK7MGd8Wu_hkJO_BpAVzLL0qu/view?usp=sharing)
* **Dataset (`darija-open-dataset`):**
  * [sentences.csv](https://github.com/darija-open-dataset/dataset/tree/main/sentences)
  * [syntactic categories](https://github.com/darija-open-dataset/dataset/tree/main/syntactic%20categories)
  * [semantic categories](https://github.com/darija-open-dataset/dataset/tree/main/semantic%20categories)
