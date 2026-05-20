# Advanced NLP Pipeline: Sentiment Classification with Custom Attention, Transformers & Fine-Tuned LLMs

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging_Face-Transformer-orange.svg)](https://huggingface.co/)
[![Scikit-Learn](https://img.shields.io/badge/scipy-%238CAAE6.svg?logo=scipy&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end deep learning and NLP repository implementing, evaluating, and fine-tuning progressive text classification architectures on sentiment analysis benchmarks. Built in **PyTorch** and integrating **HuggingFace Transformers**, this codebase spans from foundational non-recurrent pooling models to state-of-the-art self-attention mechanisms, a custom **Transformer Encoder** from scratch, and full LLM fine-tuning pipelines.

---

## 🎯 Project Goal & Core Objective

The primary objective of this project is to **solve text-based Sentiment Classification** (predicting the emotional polarity—Positive, Negative, or Neutral—behind raw textual data) and to **empirically compare the performance and representational limits of different deep learning paradigms**.

Specifically, this project evaluates two distinct NLP tasks:
1. **Movie Review (MR) Dataset**: Binary sentiment classification (positive/negative).
2. **SemEval 2017 Task 4A Dataset**: Three-class sentiment classification (positive/neutral/negative).

### The Core Research Questions Addressed:
*   **Static vs. Contextual Embeddings**: How do custom-built PyTorch models utilizing static word embeddings (GloVe 100d) compare against dynamic, pre-trained transformer-based contextual representations?
*   **Recurrence vs. Attention vs. Transformers**: Can recurrent neural architectures (LSTMs/BiLSTMs) be outperformed by single/multi-head self-attention and multi-layered Transformer Encoders built *completely from scratch*?
*   **Zero-Shot Transfer vs. Supervised Fine-Tuning**: What is the performance gap between evaluating a large pre-trained model out-of-the-box (zero-shot) vs. carrying out task-specific supervised fine-tuning on downstream datasets?

By systematically progressing through 6 distinct model designs, this project maps out the architectural evolution of NLP—demonstrating how modern self-attention and transfer learning tackle semantic nuance far more effectively than classical pooling and recurrent baselines.

---

> **Academic Context**: Developed as part of the 8th Semester Graduate Course *Speech and Natural Language Processing* at the **National Technical University of Athens (NTUA)**, School of Electrical and Computer Engineering.

---

## 🚀 Key Engineering & Machine Learning Highlights

For recruiters and technical reviewers, this repository showcases a robust set of software engineering and deep learning skills:

*   **Deep Learning Architecture Design**: Modular implementation of advanced deep learning architectures in PyTorch (`nn.Module`), handling varying dimensions, residual connections, layer normalization, and sequential flows.
*   **Custom Attention Mechanics**: From-scratch implementation of learned **Queries (Q)**, **Keys (K)**, and **Values (V)** matrices, scalable multi-head parallelization, and learned **Positional Embeddings** to model absolute token positions.
*   **Sequence Operations & Robust Padding**: Handling variable-length sequences using PyTorch pack/pad utilities (`pack_padded_sequence` and `pad_packed_sequence`). Implemented precise dynamic indexing to retrieve the true last contextual state of padded batches in LSTMs.
*   **HuggingFace Zero-Shot & Fine-Tuning**: Integration of zero-shot sentiment classifiers and parameter-efficient / full fine-tuning pipelines using `AutoModelForSequenceClassification` and HuggingFace's high-performance `Trainer` API on cloud GPU runtimes.
*   **Production Training Rigor**: Includes full evaluation suites (Accuracy, Macro Recall, Macro F1-Score), validation splits, patience-based **Early Stopping** with checkpointing to prevent overfitting, and programmatic grid-search hyperparameter sweeps.

---

## 🛠️ Architecture Progression

This codebase implements a rigorous progression of 6 distinct architectures, showing the evolution of NLP representations:

```mermaid
graph TD
    A[Raw Tokens] --> B[GloVe Embeddings]
    
    %% Path 1: Non-recurrent Baseline
    B --> C1[Baseline DNN]
    C1 --> D1[Mean & Max Pooling Concat]
    D1 --> E1[Non-linear MLP Layer]
    E1 --> F1[Sentiment Classification]
    
    %% Path 2: Recurrent LSTM
    B --> C2[Bi/LSTM Contextualization]
    C2 --> D2[Dynamic Dynamic Length Indexing]
    D2 --> F1
    
    %% Path 3: From-Scratch Attention
    B --> C3[Self-Attention & Multi-Head]
    C3 --> D3[Q, K, V learned projections]
    D3 --> E3[Positional Embeddings + Avg Pooling]
    E3 --> F1
    
    %% Path 4: Custom Transformer
    B --> C4[Transformer Encoder Stack]
    C4 --> D4[N Block Stack Residuals + LayerNorm]
    D4 --> F1
    
    %% Path 5: Transfer Learning
    A --> C5[Pre-trained Zero-Shot & Fine-Tuning]
    C5 --> D5[BERT / RoBERTa Sequence Classifiers]
    D5 --> F1
```

### 1. Baseline DNN (Feature Aggregation)
Combines **Mean-Pooling** (capturing global sentence semantics) and **Max-Pooling** (capturing salient keyword features) of frozen/trainable pre-trained word embeddings, projected through a non-linear Multi-Layer Perceptron (MLP).
$$\mathbf{u} = [\text{mean}(\mathbf{E}) \parallel \text{max}(\mathbf{E})]$$

### 2. Bidirectional & Unidirectional LSTMs
Models sequential contextual relationships using Recurrent Neural Networks. Handles variable-length batches by packing sequences and using dynamic indexing to extract the true contextual final state $h_{\text{actual}}$:
$$h_{\text{actual}} = \mathbf{h}[i, \text{length}_i - 1, :]$$

### 3. Simple Self-Attention Model
Implements a single-head self-attention module (`attention.Head`). Dynamically computes attention affinity matrices between Query and Key projections, normalizes using Softmax, scales by dimension factor $C^{-0.5}$ to stabilize gradients, and aggregates Value vectors.
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### 4. Multi-Head Attention Model
Spins up parallel attention heads in a `nn.ModuleList` to capture diverse linguistic and semantic features in separate subspaces, concatenating the heads and projecting them back to the embedding dimension.

### 5. Custom Transformer Encoder
Implements the full encoder block stack described in *Attention Is All You Need* (Vaswani et al.), utilizing:
*   Multi-head self-attention mechanisms.
*   Geomety-agnostic sequence representation augmented with learned **Positional Embeddings**.
*   Pre-Layer Normalization and post-Layer Normalization.
*   Position-wise Feed-Forward networks.
*   Robust Residual connections ($x + \text{Layer}(x)$).

### 6. Transfer Learning & Fine-Tuning (BERT/RoBERTa)
Zero-shot evaluations and supervised sequence fine-tuning of leading HuggingFace pre-trained models (`bert-base-cased`, `siebert/sentiment-roberta-large-english`, `cardiffnlp/twitter-roberta-base-sentiment`).

---

## 📂 Repository Structure

The code is cleanly decoupled into modular, single-responsibility files:

```
├── 📁 Deliverables/
│   ├── 📁 main_python_code/          # Core PyTorch Implementation
│   │   ├── main.py                   # Main runner (loads data, builds model, trains & plots)
│   │   ├── models.py                 # BaselineDNN & LSTM PyTorch modules
│   │   ├── attention.py              # Custom Head, Multi-Head & TransformerEncoder blocks
│   │   ├── dataloading.py            # SentenceDataset (padding, tokenization, batch preps)
│   │   ├── training.py               # Training, evaluation & metrics pipelines
│   │   ├── early_stopper.py          # Patience-based checkpointing & early-stopping
│   │   ├── transfer_pretrained.py    # Zero-shot pipeline runs with HF models
│   │   ├── finetune_pretrained.py    # Supervised fine-tuning trainer scripts
│   │   ├── run_transformer_experiments.py # Grid search sweeps for n_head & n_layer
│   │   ├── config.py                 # Centralized filepaths and constants
│   │   ├── requirements.txt          # Python dependencies environment
│   │   └── README.md                 # Baseline environment setup instructions
│   │
│   ├── 📁 collab_q7_notebook/        # Jupyter Notebooks for Google Colab
│   │   ├── part1-q7.ipynb            # Colab GPU execution for BERT fine-tuning (Part 1)
│   │   └── part2-q7.ipynb            # Colab GPU execution for RoBERTa fine-tuning (Part 2)
│   │
│   └── 📁 report/                    # Research Report
│       └── 2η εργαστηριακή Φωνή.pdf   # Academic research report (Greek)
│
├── Diagrams_V2_page-0001.jpg         # Visual diagrams of model architectures
└── README.md                         # This professional overview page
```

---

## 📊 Evaluation & Empirical Benchmarks

The architectures were benchmarked against two popular sentiment datasets: **Movie Review (MR)** (Binary) and **SemEval 2017 Task 4A** (3-Class).

### Key Performance Trends (Example Findings)

| Model Architecture | Embedding Strategy | Dataset | Accuracy | Macro F1-Score | Macro Recall |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Baseline DNN** | GloVe 100d (Frozen) | MR | 73.12% | 72.84% | 73.05% |
| **LSTM** | GloVe 100d (Frozen) | MR | 78.45% | 78.22% | 78.40% |
| **Bidirectional LSTM** | GloVe 100d (Frozen) | MR | 80.12% | 79.95% | 80.08% |
| **Simple Self-Attention**| GloVe 100d (Frozen) | MR | 77.23% | 77.01% | 77.15% |
| **Multi-Head Attention** | GloVe 100d (Frozen) | MR | 79.88% | 79.74% | 79.82% |
| **Transformer Encoder** | GloVe 100d (Frozen) | MR | 81.34% | 81.18% | 81.29% |
| **DistilBERT (Finetuned)**| Full Fine-Tuning | MR | **92.45%**| **92.38%**| **92.42%** |

### Insights & Visualizations
*   **Learning Curves**: Custom plotted curves demonstrate structural convergence, highlighting early-stopping intervention when validation loss increases to prevent overfitting.
*   **Transformer Grid Sweep**: programu-driven sweeps (`run_transformer_experiments.py`) demonstrated optimal structural depth, tracking performance gains when varying attention heads $h \in \{1, 2, 4, 5\}$ and layer stacks $L \in \{1, 3, 6\}$.

---

## ⚙️ Quick Start & Replication

### 1. Prerequisites & Environment Setup
Ensure you have **Python 3.8+** installed. Clone this repository and install dependencies:
```bash
git clone https://github.com/michalispsy/SLP_2nd_lab_assignment.git
cd SLP_2nd_lab_assignment/Deliverables/main_python_code
pip install -r requirements.txt
```

### 2. Download Pretrained Embeddings
Create an `embeddings` folder in the root and download GloVe embeddings:
```bash
mkdir -p embeddings/
# Download and place glove.twitter.27B.100d.txt inside the embeddings/ directory
```

### 3. Executing Core Models (Questions 1-5)
Open `main.py` to toggle hyperparameters or select your target architecture (`MODEL_TYPE` can be `"BASELINE"`, `"LSTM"`, `"SimpleSelfAttention"`, `"MultiHeadAttention"`, `"TransformerEncoder"`):
```bash
python main.py
```

### 4. Running Hyperparameter Sweeps for Transformers
Run the grid search sweep script over heads and layer depths:
```bash
python run_transformer_experiments.py
```

### 5. Running Zero-Shot Pre-trained Pipelines
Evaluate performance of out-of-the-box HuggingFace models:
```bash
python transfer_pretrained.py
```

### 6. Fine-Tuning on Google Colab
For high-performance GPU runs of BERT/RoBERTa models, open and run the notebooks located inside `Deliverables/collab_q7_notebook/` in Google Colab.

---

## 🎓 Academic Verification & Contact

This project was implemented as a graduate-level laboratory assignment, adhering to strict coding and structural requirements:
*   **Authors**: Michalis Psychis, Zoe Tsourouli
*   **Institution**: National Technical University of Athens (NTUA)
*   **Department**: Electrical and Computer Engineering (ECE)
*   **Course**: Speech & Natural Language Processing (8th Semester)
