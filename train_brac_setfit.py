"""
SetFit Training Script for BRAC Tools Classification
=====================================================
Trains a SetFit classifier on 20 BRAC procurement tool functions.
Uses the prepared dataset (cleaned, deduped, with none class + hard confusion pairs).

Patches SetFit to work with transformers 5.x
"""

import json
import os
import sys
import time

# ============================================================
# PATCH: Fix SetFit compatibility with transformers >= 5.0
# Must be done BEFORE importing setfit
# ============================================================
import transformers.training_args as _ta
if not hasattr(_ta, 'default_logdir'):
    def _default_logdir():
        import datetime, socket
        current_time = datetime.datetime.now().strftime("%b%d_%H-%M-%S")
        return os.path.join("runs", current_time + "_" + socket.gethostname())
    _ta.default_logdir = _default_logdir
    print("[PATCH] Added default_logdir to transformers.training_args")

from setfit import SetFitModel, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report
import torch
import numpy as np

# ============================================================
# CONFIG
# ============================================================
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, 90MB

DATA_DIR = "brac data/prepared"
TRAIN_FILE = os.path.join(DATA_DIR, "brac_train.json")
VAL_FILE = os.path.join(DATA_DIR, "brac_val.json")
TEST_FILE = os.path.join(DATA_DIR, "brac_test.json")
LABEL_MAP_FILE = os.path.join(DATA_DIR, "label_map.json")
OUTPUT_DIR = "models/brac_setfit_classifier"

# Training hyperparameters
NUM_EPOCHS_BODY = 3        # Epochs for contrastive fine-tuning
NUM_EPOCHS_HEAD = 50       # Epochs for classification head (internal)
BATCH_SIZE = 32            # Batch size for contrastive training
NUM_ITERATIONS = 30        # Number of text pairs per class per epoch
LEARNING_RATE = 2e-5       # LR for body fine-tuning

print("=" * 60)
print("BRAC SetFit Tool Classifier Training")
print("=" * 60)
print(f"Model: {MODEL_NAME}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA available: {torch.cuda.is_available()}")

# ============================================================
# LOAD DATA
# ============================================================
print("\n[1/5] Loading prepared data...")

with open(TRAIN_FILE, 'r', encoding='utf-8') as f:
    train_data = json.load(f)

with open(VAL_FILE, 'r', encoding='utf-8') as f:
    val_data = json.load(f)

with open(TEST_FILE, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

with open(LABEL_MAP_FILE, 'r', encoding='utf-8') as f:
    label_map = json.load(f)

# Create mappings
label2id = label_map
id2label = {v: k for k, v in label2id.items()}
function_names = [id2label[i] for i in range(len(id2label))]

print(f"  Functions: {len(function_names)}")
print(f"  Train: {len(train_data)} samples")
print(f"  Val:   {len(val_data)} samples")
print(f"  Test:  {len(test_data)} samples")

# Extract texts and labels
train_texts = [ex["user"] for ex in train_data]
train_labels = [label2id[ex["target_function"]] for ex in train_data]

val_texts = [ex["user"] for ex in val_data]
val_labels = [label2id[ex["target_function"]] for ex in val_data]

test_texts = [ex["user"] for ex in test_data]
test_labels = [label2id[ex["target_function"]] for ex in test_data]

# Create HuggingFace datasets
train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
val_dataset = Dataset.from_dict({"text": val_texts, "label": val_labels})
test_dataset = Dataset.from_dict({"text": test_texts, "label": test_labels})

# ============================================================
# INITIALIZE MODEL
# ============================================================
print("\n[2/5] Loading SetFit model...")

from sentence_transformers import SentenceTransformer
from setfit.modeling import SetFitHead

model_body = SentenceTransformer(MODEL_NAME)
embedding_dim = model_body.get_sentence_embedding_dimension()

model = SetFitModel(
    model_body=model_body,
    model_head=SetFitHead(
        in_features=embedding_dim,
        out_features=len(function_names),
        multitarget=False,
    ),
    labels=function_names,
)

print(f"  Model loaded: {MODEL_NAME}")
print(f"  Embedding dimension: {embedding_dim}")
print(f"  Classification head: {embedding_dim} -> {len(function_names)} classes")

# ============================================================
# TRAINING
# ============================================================
print("\n[3/5] Training...")

def compute_metrics(y_pred, y_true):
    acc = accuracy_score(y_true, y_pred)
    return {"accuracy": acc}

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    batch_size=BATCH_SIZE,
    num_epochs=NUM_EPOCHS_BODY,
    num_iterations=NUM_ITERATIONS,
    body_learning_rate=LEARNING_RATE,
    head_learning_rate=1e-2,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_embedding_loss",
    greater_is_better=False,
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    metric=compute_metrics,
)

start_time = time.time()
trainer.train()
train_time = time.time() - start_time

print(f"\n  Training completed in {train_time:.1f}s ({train_time/60:.1f} min)")

# ============================================================
# EVALUATION ON VALIDATION SET
# ============================================================
print("\n[4/5] Evaluating on validation set...")

val_predictions = model.predict(val_texts)
if isinstance(val_predictions, torch.Tensor):
    val_predictions = val_predictions.cpu().numpy()

val_preds_int = []
for p in val_predictions:
    if isinstance(p, str):
        val_preds_int.append(label2id.get(p, -1))
    else:
        val_preds_int.append(int(p))
val_preds_int = np.array(val_preds_int)
val_labels_int = np.array([int(l) for l in val_labels])

val_accuracy = accuracy_score(val_labels_int, val_preds_int)
print(f"\n  Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.1f}%)")

val_labels_str = [id2label[int(l)] for l in val_labels_int]
val_preds_str = [id2label.get(int(p), f"UNKNOWN_{p}") for p in val_preds_int]

present_labels = sorted(set(val_labels_str + val_preds_str))
report = classification_report(
    val_labels_str, val_preds_str,
    labels=present_labels,
    output_dict=True,
    zero_division=0
)

print(f"\n  Macro F1:    {report['macro avg']['f1-score']:.4f}")
print(f"  Weighted F1: {report['weighted avg']['f1-score']:.4f}")

# ============================================================
# EVALUATION ON TEST SET
# ============================================================
print("\n  Evaluating on test set...")

test_predictions = model.predict(test_texts)
if isinstance(test_predictions, torch.Tensor):
    test_predictions = test_predictions.cpu().numpy()

test_preds_int = []
for p in test_predictions:
    if isinstance(p, str):
        test_preds_int.append(label2id.get(p, -1))
    else:
        test_preds_int.append(int(p))
test_preds_int = np.array(test_preds_int)
test_labels_int = np.array([int(l) for l in test_labels])

test_accuracy = accuracy_score(test_labels_int, test_preds_int)
print(f"\n  Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.1f}%)")

test_labels_str = [id2label[int(l)] for l in test_labels_int]
test_preds_str = [id2label.get(int(p), f"UNKNOWN_{p}") for p in test_preds_int]

present_labels_test = sorted(set(test_labels_str + test_preds_str))
report_test = classification_report(
    test_labels_str, test_preds_str,
    labels=present_labels_test,
    zero_division=0
)

print(f"\n  Full Test Classification Report:")
print(report_test)

# Show misclassifications
print("\n  Misclassified examples:")
misclassified = []
for i, (true, pred) in enumerate(zip(test_labels_str, test_preds_str)):
    if true != pred:
        misclassified.append({
            "query": test_texts[i],
            "true": true,
            "predicted": pred
        })

for m in misclassified[:20]:
    print(f"    Q: {m['query'][:70]}")
    print(f"    True: {m['true']}  |  Pred: {m['predicted']}")
    print()

if len(misclassified) > 20:
    print(f"    ... and {len(misclassified) - 20} more")

# ============================================================
# SAVE MODEL
# ============================================================
print(f"\n[5/5] Saving model to {OUTPUT_DIR}...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)

# Save label mapping
label_mapping = {
    "label2id": label2id,
    "id2label": {str(k): v for k, v in id2label.items()},
    "function_names": function_names,
}
with open(os.path.join(OUTPUT_DIR, "label_mapping.json"), 'w', encoding='utf-8') as f:
    json.dump(label_mapping, f, indent=2, ensure_ascii=False)

print(f"  Model + label mapping saved!")

# ============================================================
# QUICK INFERENCE TEST
# ============================================================
print("\n" + "=" * 60)
print("Quick Inference Test (BRAC Procurement)")
print("=" * 60)

test_queries = [
    "check status of requisition REQ-2024-001",
    "show me my recent purchase orders",
    "who created requisition 44321",
    "what brands are available for laptop in the FA",
    "how many items are in FA 441",
    "what does the procurement policy say about single sourcing",
    "who can approve a 10 lakh purchase",
    "search the web for cement prices",
    "upload this document to knowledge base",
    "write me an email about procurement",
    "hello how are you",
    "req 5512 er tender ki hoise",
    "amar PO gulo dekhao",
    "how many framework agreements exist",
    "search our internal docs for HR policy",
]

predictions = model.predict(test_queries)
if isinstance(predictions, torch.Tensor):
    predictions = predictions.cpu().numpy()

for query, pred in zip(test_queries, predictions):
    if isinstance(pred, str):
        func_name = pred
    else:
        func_name = id2label.get(int(pred), f"UNKNOWN_{pred}")
    print(f"  Q: {query}")
    print(f"  -> {func_name}")
    print()

print("=" * 60)
print("DONE! Model saved to:", OUTPUT_DIR)
print(f"Training time: {train_time:.1f}s ({train_time/60:.1f} min)")
print("=" * 60)
