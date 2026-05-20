"""
Ερώτημα 5: TransformerEncoder Hyperparameter Experiments
Αυτοματοποιημένο script που τρέχει τον TransformerEncoder με διαφορετικές
τιμές n_head και n_layer και αποθηκεύει τα αποτελέσματα σε πίνακα.
"""
import os
import warnings
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score
from config import EMB_PATH
from dataloading import SentenceDataset
from attention import TransformerEncoderModel
from training import train_dataset, eval_dataset, torch_train_val_split
from early_stopper import EarlyStopper
from utils.load_datasets import load_MR, load_Semeval2017A
from utils.load_embeddings import load_word_vectors

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

########################################################
# Configuration
########################################################
EMBEDDINGS = os.path.join(EMB_PATH, "glove.twitter.27B.100d.txt")
EMB_DIM = 100
BATCH_SIZE = 128
EPOCHS = 50
PATIENCE = 5
DATASET = "Semeval2017A"

# Device selection
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.xpu.is_available():
    DEVICE = torch.device("xpu")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")

# Hyperparameter configurations to test
# n_head must divide EMB_DIM (100): valid values = 1, 2, 4, 5, 10, 20, 25, 50
CONFIGS = [
    {"n_head": 1, "n_layer": 3},
    {"n_head": 2, "n_layer": 3},
    {"n_head": 4, "n_layer": 3},
    {"n_head": 5, "n_layer": 3},
    {"n_head": 4, "n_layer": 1},
    {"n_head": 4, "n_layer": 6},
]

########################################################
# Load data (once, shared across all experiments)
########################################################
print("Loading word embeddings...")
word2idx, idx2word, embeddings = load_word_vectors(EMBEDDINGS, EMB_DIM)

if DATASET == "Semeval2017A":
    X_train, y_train, X_test, y_test = load_Semeval2017A()
elif DATASET == "MR":
    X_train, y_train, X_test, y_test = load_MR()
else:
    raise ValueError("Invalid dataset")

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)
n_classes = le.classes_.size
out_size = 1 if n_classes == 2 else n_classes

train_set = SentenceDataset(X_train, y_train, word2idx)
test_set = SentenceDataset(X_test, y_test, word2idx)

train_loader, val_loader = torch_train_val_split(
    train_set, batch_train=BATCH_SIZE, batch_eval=BATCH_SIZE, val_size=0.2)
test_loader = DataLoader(dataset=test_set, batch_size=BATCH_SIZE, shuffle=False)

########################################################
# Run experiments
########################################################
results = []

for i, config in enumerate(CONFIGS):
    n_head = config["n_head"]
    n_layer = config["n_layer"]

    print(f"\n{'='*60}")
    print(f"Experiment {i+1}/{len(CONFIGS)}: n_head={n_head}, n_layer={n_layer}")
    print(f"{'='*60}")

    # Create model
    model = TransformerEncoderModel(
        output_size=out_size,
        embeddings=embeddings,
        n_head=n_head,
        n_layer=n_layer,
    )
    model.to(DEVICE)

    # Loss & optimizer
    if n_classes == 2:
        criterion = torch.nn.BCEWithLogitsLoss()
    else:
        criterion = torch.nn.CrossEntropyLoss()

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=0.001)

    # Early stopping
    save_path = f'best_model_TransformerEncoder_h{n_head}_l{n_layer}_{DATASET}.pt'
    early_stopper = EarlyStopper(model, save_path=save_path, patience=PATIENCE)

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        train_dataset(epoch, train_loader, model, criterion, optimizer)

        train_loss, _ = eval_dataset(train_loader, model, criterion)
        val_loss, _ = eval_dataset(val_loader, model, criterion)

        print(f"  Epoch {epoch}/{EPOCHS} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if early_stopper.early_stop(val_loss):
            print(f"  Early stopping at epoch {epoch}")
            break

    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    test_loss, (y_test_gold, y_test_pred) = eval_dataset(test_loader, model, criterion)

    acc = accuracy_score(y_test_gold, y_test_pred)
    f1 = f1_score(y_test_gold, y_test_pred, average='macro')
    recall = recall_score(y_test_gold, y_test_pred, average='macro')

    results.append({
        "n_head": n_head,
        "n_layer": n_layer,
        "accuracy": acc,
        "f1": f1,
        "recall": recall,
        "epochs": epoch,
    })

    print(f"  Accuracy: {acc*100:.2f}% | F1: {f1*100:.2f}% | Recall: {recall*100:.2f}%")

########################################################
# Print summary table
########################################################
print(f"\n{'='*80}")
print(f"ΑΠΟΤΕΛΕΣΜΑΤΑ ΠΕΙΡΑΜΑΤΩΝ - TransformerEncoder ({DATASET})")
print(f"{'='*80}")
print(f"{'n_head':>6} | {'n_layer':>7} | {'Accuracy':>10} | {'F1 (Macro)':>10} | {'Recall':>10} | {'Epochs':>6}")
print("-" * 80)
for r in results:
    print(f"{r['n_head']:>6} | {r['n_layer']:>7} | {r['accuracy']*100:>9.2f}% | {r['f1']*100:>9.2f}% | {r['recall']*100:>9.2f}% | {r['epochs']:>6}")

# Find best configuration
best = max(results, key=lambda x: x["f1"])
print(f"\n Καλύτερη παραμετροποίηση: n_head={best['n_head']}, n_layer={best['n_layer']}")
print(f"   Accuracy: {best['accuracy']*100:.2f}% | F1: {best['f1']*100:.2f}% | Recall: {best['recall']*100:.2f}%")
