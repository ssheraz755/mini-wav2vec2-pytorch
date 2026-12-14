# Mini wav2vec 2.0: Small-Scale PyTorch Replication

A from-scratch, pedagogical PyTorch implementation of **wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations** (Baevski et al., NeurIPS 2020), scaled down to run end-to-end on a single free Google Colab **Tesla T4 GPU** and consumer hardware.

> **Reference Paper:** Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, Michael Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS 2020.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture & Implementation Details](#architecture--implementation-details)
3. [Experimental Setup](#experimental-setup)
4. [Experiment Report & Results](#experiment-report--results)
5. [Engineering Lessons & Troubleshooting Log](#engineering-lessons--troubleshooting-log)
6. [How to Run](#how-to-run)

---

## Project Overview

The original wav2vec 2.0 paper trains 95M–317M parameter models across 64–128 V100 GPUs on 960 to 53,200 hours of unlabeled speech. The goal of this repository is to implement **every core architectural mechanism and training objective** in clean, readable PyTorch—and verify their behavior empirically at small scale on LibriSpeech (`dev-clean`).

### Implemented Mechanisms
- **7-Layer Convolutional Feature Encoder** operating directly on normalized 16 kHz raw waveforms
- **Product Quantization Module** with $G=2$ codebooks, $V=320$ entries per codebook, straight-through **Gumbel-Softmax**, and temperature annealing
- **Span Masking in Latent Space** ($p=0.065$, span $M=10$, ~49% masked frames) with a learnable shared mask embedding
- **Contextualized Transformer Network** with grouped convolutional relative positional embeddings
- **Joint Pre-training Objective** combining Contrastive Loss ($\mathcal{L}_m$) over $K=100$ same-utterance distractors and Codebook Diversity Loss ($\mathcal{L}_d$)
- **Supervised CTC Fine-Tuning & Greedy Decoding** with Character Error Rate (CER) and Word Error Rate (WER) evaluation via `jiwer`

---

## Architecture & Implementation Details

| Component | Paper (`BASE` Config) | Mini Implementation (This Repo) | Key Implementation Notes |
| :--- | :--- | :--- | :--- |
| **Input Audio** | 16 kHz raw waveform (15.6s crops) | 16 kHz raw waveform (4.0s crops / 64,000 samples) | Zero-mean, unit-variance utterance normalization |
| **Feature Encoder** | 7 Conv1D blocks, 512 ch, kernels `(10,3,3,3,3,2,2)`, strides `(5,2,2,2,2,2,2)` | Identical 7 Conv1D blocks, 512 ch, total stride `320` (~49 Hz / 20 ms step) | `Conv1d` $\rightarrow$ `LayerNorm` $\rightarrow$ `GELU`; exact frame length tracked via `get_feat_lens()` |
| **Positional Encoding** | Conv1D (`kernel=128`, `groups=16`) + GELU | Conv1D (`kernel=128`, `groups=16`) + GELU | Even-kernel output trimmed by 1 step to preserve sequence length $T$ |
| **Context Network** | 12 Transformer layers, `dim=768`, `ffn=3072`, `heads=8` | 4 Pre-LN Transformer layers (`norm_first=True`), `dim=256`, `ffn=1024`, `heads=4` | Pre-LN improves gradient stability on short training runs |
| **Quantizer** | $G=2$, $V=320$ (102.4k codewords), Gumbel-Softmax $\tau: 2.0 \rightarrow 0.5$ | $G=2$, $V=320$ (102.4k codewords), Gumbel-Softmax $\tau: 2.0 \rightarrow 0.5$ | `to_logits` initialized with $\mathcal{N}(0, 0.02)$ to prevent early codebook collapse |
| **Masking** | $p=0.065$, $M=10$ consecutive steps | $p=0.065$, $M=10$ consecutive steps | Applied before Context Network only; Quantizer sees unmasked encoder features |
| **Contrastive Loss** | Cosine similarity, $\kappa=0.1$, $K=100$ distractors | Cosine similarity, $\kappa=0.1$, $K=100$ distractors | Distractors sampled strictly from other masked steps of the same utterance |
| **Fine-Tuning Head** | Linear projection + CTC Loss | Linear projection (`256 -> 28` chars) + `nn.CTCLoss` | Vocabulary: `<blank>`, space, and `a–z` |

---

## Experimental Setup

- **Hardware:** Single NVIDIA Tesla T4 GPU (15 GB VRAM, Google Colab Free Tier)
- **Dataset:** LibriSpeech `dev-clean` (16 kHz speech audio)
  - **Self-Supervised Pre-training:** 3,000 gradient updates, batch size 12, 4-second random audio crops (`64,000` samples), AdamW (`peak_lr=5e-4`, 8% linear warmup + linear decay), diversity weight $\alpha=0.2$, Gumbel temperature $\tau$ annealed from `2.0` to `0.5`.
  - **Supervised CTC Fine-tuning:** 300 labeled utterances for training, 60 held-out utterances for validation (`max_sec=7.0`), 35 epochs, batch size 8, AdamW (`lr=3e-4`, gradient clipping `1.0`).
  - **Controlled Baseline:** Identical architecture and fine-tuning hyperparameters initialized from random weights (**From Scratch**) without self-supervised pre-training.

---

## Experiment Report & Results

### 1. Pre-Training Dynamics & Codebook Utilization

![Pre-training Diagnostics](assets/pretraining_diagnostics.png)

- **Healthy Codebook Utilization:** Across all 3,000 pre-training steps, active codewords remained at **317–320 out of 320** in both codebook groups ($G_0, G_1$), with diversity loss $L_d \approx 0.000$ while temperature $\tau$ annealed smoothly from `2.0` down to `0.500`.
- **Contrastive Loss Behavior:** Contrastive loss $L_m$ remained near the uniform-chance ceiling $\ln(101) \approx 4.615$ (`1` positive target vs. `100` within-clip distractors). At small data/step scale (3k steps on 4s crops vs. 400k steps on 960h+ in the paper), the contrastive task acts as a tough bottleneck before representations sharply separate.

### 2. Fine-Tuning Comparison: Pre-Trained vs. From Scratch

![Fine-Tuning Comparison](assets/finetuning_comparison.png)

| Model Variant | Pre-training | Final Train CTC Loss | Validation CER (%) | Validation WER (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Mini wav2vec 2.0 (Pre-trained)** | 3,000 steps (unlabeled audio) | 1.570 | **76.3%** | 102.4% |
| **Random Init (From Scratch)** | None | 1.550 | **76.1%** | 101.0% |

### 3. Sample Validation Predictions (Epoch 35, Greedy CTC Decoding)

```text
REF : simmer for a minute or two and serve in a tureen
PRED: h hit t ley yat tc e  to

REF : sufficient to serve with five or six mackerel
PRED: hieth il   ed e r e s
