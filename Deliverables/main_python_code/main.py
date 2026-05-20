import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim 


from config import EMB_PATH
from dataloading import SentenceDataset
from models import BaselineDNN, LSTM
from attention import SimpleSelfAttentionModel, MultiHeadAttentionModel, TransformerEncoderModel
from training import train_dataset, eval_dataset, torch_train_val_split
from utils.load_datasets import load_MR, load_Semeval2017A
from utils.load_embeddings import load_word_vectors


import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, recall_score
import numpy as np
from early_stopper import EarlyStopper

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

########################################################
# Configuration
########################################################


# Download the embeddings of your choice
# for example http://nlp.stanford.edu/data/glove.6B.zip

EMBEDDINGS = os.path.join(EMB_PATH, "glove.twitter.27B.100d.txt")

EMB_DIM = 100

EMB_TRAINABLE = False
BATCH_SIZE = 128
EPOCHS = 50
PATIENCE = 5
DATASET = "MR"  # options: "MR", "Semeval2017A"

# Επιλογες: "BASELINE", "LSTM", "SimpleSelfAttention", "MultiHeadAttention", "TransformerEncoder"
MODEL_TYPE = "LSTM"

# if your computer has a CUDA/XPU compatible gpu use it, otherwise use the cpu
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.xpu.is_available():
    DEVICE = torch.device("xpu")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")

########################################################
# Define PyTorch datasets and dataloaders
########################################################

print("loading word embeddings...")
word2idx, idx2word, embeddings = load_word_vectors(EMBEDDINGS, EMB_DIM)

if DATASET == "Semeval2017A":
    X_train, y_train, X_test, y_test = load_Semeval2017A()
elif DATASET == "MR":
    X_train, y_train, X_test, y_test = load_MR()
else:
    raise ValueError("Invalid dataset")

# convert data labels from strings to integers
le = LabelEncoder()
y_train = le.fit_transform(y_train)  # EX1
y_test = le.transform(y_test)  # EX1
n_classes = le.classes_.size  # EX1

print(f"\n--- Ζητούμενο 1 ---")
print(f"Αντιστοίχιση κλάσεων: {dict(enumerate(le.classes_))}")
print(f"Συνολικές κλάσεις: {n_classes}")
print("\nΠρώτα 10 labels εκπαίδευσης (Original -> Encoded):")
for i in range(10):
    print(f"{y_train[i]} -> {y_train[i]}")
print("--------------------------------------------------\n")

# Define our PyTorch-based Dataset
train_set = SentenceDataset(X_train, y_train, word2idx)
test_set = SentenceDataset(X_test, y_test, word2idx)

# EX3: εκτυπωση 5 padded δειγματων
print("\n--- Ζητούμενο 3: Πρώτα 5 Δείγματα από το __getitem__ ---")
for i in range(5):
    padded_seq, label, real_length = train_set[i]
    
    print(f"\nΔείγμα {i+1}:")
    print(f"Αρχικό κείμενο: {X_train[i]}")
    print(f"Padded IDs (Μέγεθος {len(padded_seq)}): {padded_seq.tolist()}")
    print(f"Label ID: {label}")
    print(f"Πραγματικό Μήκος λέξεων: {real_length}")
print("----------------------------------------------------------\n")


# EX7 - train/val split (Q2.1)
train_loader, val_loader = torch_train_val_split(
    train_set, batch_train=BATCH_SIZE, batch_eval=BATCH_SIZE, val_size=0.2)

test_loader = DataLoader(dataset=test_set, 
                         batch_size=BATCH_SIZE, 
                         shuffle=False)

#############################################################################
# Model Definition (Model, Loss Function, Optimizer)
#############################################################################
# 2 κλασεις -> 1 νευρωνας εξοδου (BCEWithLogitsLoss), >2 -> n_classes (CrossEntropyLoss)
out_features = 1 if n_classes == 2 else n_classes

if MODEL_TYPE == "BASELINE":
    model = BaselineDNN(output_size=out_features,
                        embeddings=embeddings,
                        trainable_emb=EMB_TRAINABLE)
#Q2.1
elif MODEL_TYPE == "LSTM":
    model = LSTM(output_size=out_features,     
                 embeddings=embeddings,
                 trainable_emb=EMB_TRAINABLE,
                 bidirectional=False)  #bidrectional=False 2.2.2 but =True 2.2.3
elif MODEL_TYPE == "SimpleSelfAttention":
    model = SimpleSelfAttentionModel(output_size=out_features,
                                    embeddings=embeddings)
elif MODEL_TYPE == "MultiHeadAttention":
    model = MultiHeadAttentionModel(output_size=out_features,
                                   embeddings=embeddings)
elif MODEL_TYPE == "TransformerEncoder":
    model = TransformerEncoderModel(output_size=out_features,
                                   embeddings=embeddings)
else:
    raise ValueError(f"Invalid model: {MODEL_TYPE}")

model.to(DEVICE)
print(model)

if n_classes == 2:
    criterion = torch.nn.BCEWithLogitsLoss()
else:
    criterion = torch.nn.CrossEntropyLoss()

# μονο τα trainable βαρη
parameters = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.Adam(parameters, lr=0.001)

#############################################################################
# Training Pipeline (Q2.1 - Early Stopping)
#############################################################################
early_stopper = EarlyStopper(model=model, save_path=f"{MODEL_TYPE}_best_model.pt", patience=5)

train_losses = []
test_losses = []
val_losses = []

for epoch in range(1, EPOCHS + 1):
    train_dataset(epoch, train_loader, model, criterion, optimizer)

    train_loss, (y_train_gold, y_train_pred) = eval_dataset(train_loader,
                                                            model,
                                                            criterion)

    test_loss, (y_test_gold, y_test_pred) = eval_dataset(test_loader,
                                                         model,
                                                         criterion)

    #Q2.1
    val_loss, _ = eval_dataset(val_loader, model, criterion)

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    val_losses.append(val_loss)

    #Q2.1
    if epoch == EPOCHS:
        final_y_true = y_test_gold
        final_y_pred = y_test_pred

    print(f"Epoch: {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # EARLY STOPPING
    if early_stopper.early_stop(val_loss):
        print(f"Early stopping triggered at epoch {epoch}!")
        break

    final_y_true = y_test_gold
    final_y_pred = y_test_pred

#############################################################################
# EX10: μετρικες αξιολογησης στο test set
#############################################################################
acc = accuracy_score(final_y_true, final_y_pred)
f1 = f1_score(final_y_true, final_y_pred, average='macro')
recall = recall_score(final_y_true, final_y_pred, average='macro')

print(f"\n --- Τελικά Αποτελέσματα στο {DATASET} (Test Set) ---")
print(f"Accuracy : {acc * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}% (Macro)")
print(f"Recall   : {recall * 100:.2f}% (Macro)")

#############################################################################
# EX10: Learning Curves
#############################################################################
plt.figure(figsize=(10, 6))
actual_epochs = len(train_losses)
plt.plot(range(1, actual_epochs + 1), train_losses, label='Training Loss', color='blue', linewidth=2)
plt.plot(range(1, actual_epochs + 1), test_losses, label='Test Loss', color='red', linewidth=2, linestyle='--')
plt.title(f'Learning Curves ({MODEL_TYPE} - {DATASET})', fontsize=16)
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.xticks(range(1, actual_epochs + 1))
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig(f'learning_curves_{MODEL_TYPE}_{DATASET}.png', bbox_inches='tight')
print(f"\n Το γράφημα αποθηκεύτηκε ως 'learning_curves_{MODEL_TYPE}_{DATASET}.png'")
plt.show()
