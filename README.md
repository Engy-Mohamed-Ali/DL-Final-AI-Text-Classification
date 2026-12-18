# AI vs. Human Text Detection — Transformers Branch (`transformers-BERT-RoBERTa`)

Binary text classification project distinguishing **AI-generated (ChatGPT)** text (`label = 1`) from **Human-written** text (`label = 0`) using the [`Hello-SimpleAI/HC3`](https://huggingface.co/datasets/Hello-SimpleAI/HC3) dataset.

This branch contains the **Phase 0 Data Preparation**, **Phase 1 Transformer Experiments (`bert-base-uncased` & `roberta-base`)**, and the **Phase 2 Shared Evaluation & Inference Pipeline**.

---

## Repository Structure

```text
├── data/
│   ├── dataset_summary.json               # Split statistics & class balance
│   └── split_ids.csv                      # Question-level split mapping (0% leakage)
├── notebooks/
│   ├── 01_data_preparation.ipynb          # Dataset loading, cleaning & 70/10/20 splitting
│   ├── 02_transformers_bert_roberta.ipynb # 12 controlled BERT & RoBERTa experiments
│   └── 03_evaluation_and_inference.ipynb  # Test evaluation, plots, error analysis & inference
├── logs/
│   ├── transformers_log.json              # Full epoch-by-epoch logs for all 12 runs
│   ├── test_evaluation_results.csv        # Final test-set metrics table
│   └── test_evaluation_results.json       # Final test-set metrics (JSON)
├── figures/
│   ├── test_confusion_matrices.png        # Test-set confusion matrices
│   ├── train_val_curves.png               # Training & validation loss/accuracy curves
│   ├── val_acc_vs_lr.png                  # Best validation accuracy vs. learning rate
│   └── error_analysis_topic_length.png    # Accuracy breakdown by topic & text length
├── requirements.txt
└── .gitignore

```

> **Note on Heavy Files:** Large dataset splits (`data/train.csv`, `data/val.csv`, `data/test.csv`) and the 4 winning model checkpoints (`checkpoints/<run_key>/best.pt`) are excluded from Git via `.gitignore` and hosted on Google Drive.

---

## Dataset & Splits (`01_data_preparation.ipynb`)

* **Source:** `Hello-SimpleAI/HC3` (English, across `reddit_eli5`, `finance`, `medicine`, `open_qa`, and `wiki_csai`).
* **Leakage Prevention:** Split **70% / 10% / 20%** strictly at the **question level** (`0%` question overlap across splits) with balanced class stratification.
* **Split Sizes:**
* **Train:** 33,316 samples (16,658 Human / 16,658 AI)
* **Validation:** 4,770 samples (2,385 Human / 2,385 AI)
* **Test:** 9,644 samples (4,822 Human / 4,822 AI) — held out untouched until final evaluation.


* **Input Variants:** Every sample includes both `raw_text` and `preprocessed_text` (lowercased, punctuation/stop-words removed, lemmatized).

---

## Transformer Experiments (`02_transformers_bert_roberta.ipynb`)

Executed **12 controlled experiments** (6 for `bert-base-uncased`, 6 for `roberta-base`) at `max_length = 384`, `batch_size = 32`, mixed precision (`bfloat16`), comparing:

* Learning rates (`2e-5` vs. `5e-5` fine-tuned; `1e-3` frozen)
* Dropout (`0.1` vs. `0.3`)
* Encoder strategy (`finetune_last2` vs. `frozen`)
* Classification head (`required` 5-layer MLP vs. `alternative` 2-layer MLP)
* Input representation (`raw` vs. `preprocessed`)

### Final Test-Set Results (`03_evaluation_and_inference.ipynb`)

*Positive Class = `1` (AI-generated) | Sigmoid Threshold = `0.5` | Evaluated on 9,644 untouched test samples*

| Model | Input | Winning Run | Accuracy | Precision | Recall | Specificity | F1-Score | Inference (ms/sample) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RoBERTa** | Raw | `roberta_R2_raw_ft_lr5e5_do01` | **99.82%** | **99.96%** | 99.69% | **99.96%** | **99.82%** | 31.33 ms |
| **BERT** | Raw | `bert_R5_raw_ft_althead` | 98.98% | 98.20% | **99.79%** | 98.18% | 98.99% | 32.14 ms |
| **RoBERTa** | Preprocessed | `roberta_R6_prep_ft_best` | 97.63% | 96.99% | 98.30% | 96.95% | 97.64% | 30.79 ms |
| **BERT** | Preprocessed | `bert_R6_prep_ft_best` | 96.20% | 93.67% | 99.09% | 93.30% | 96.30% | 32.15 ms |

### Key Findings

* **RoBERTa Raw** achieves **99.82% accuracy / F1** with only **17 errors** out of 9,644 test samples (2 False Positives, 15 False Negatives).
* **Preprocessing degrades performance** on both transformers (BERT: `-2.78%` acc; RoBERTa: `-2.19%` acc) and sharply increases False Positives, confirming that punctuation, casing, and function-word structure are key signals for AI text detection.
* **Error Analysis:** Errors concentrate on short, encyclopedic answers (`open_qa`: 98.30%; `1–50` words: 99.42%), while longer texts (`350+` words) reach **100.00%** accuracy.

---

## Integrating Recurrent Models (RNN / LSTM)

`03_evaluation_and_inference.ipynb` is pre-configured to automatically evaluate **all 8 winning models** (RNN, LSTM, BERT, RoBERTa — raw & preprocessed) together:

1. Train RNN & LSTM using the same frozen `data/train.csv` and `data/val.csv` splits.
2. Save run logs to `logs/recurrent_log.json` with keys: `run_key`, `model_short` (`"rnn"` / `"lstm"`), `input_variant` (`"raw"` / `"preprocessed"`), `lr`, `dropout`, `embed_dim`, `hidden_dim`, `num_layers`, `bidirectional`, `max_length`, `train_losses`, `val_losses`, `train_accs`, `val_accs`, `best_val_acc`, `best_val_loss`, `best_ckpt_path`, and `vocab_path`.
3. Re-run `03_evaluation_and_inference.ipynb` to generate the combined 8-model tables and figures.

---

## Disclaimer

Model outputs (`predict_text`) are **probabilistic estimates** based on statistical patterns in the training data and **do not constitute proof of authorship**.

