"""
SetFit Training Script for Function Classification
===================================================
Trains a SetFit classifier on 150 healthcare functions.
Uses sentence-transformers for contrastive learning + logistic regression head.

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
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import torch
import numpy as np

# ============================================================
# CONFIG
# ============================================================
# Model: all-MiniLM-L6-v2 is fast and great for classification (384 dim)
# Alternative: all-mpnet-base-v2 (768 dim, slower but more accurate)
# MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"  # Best quality, 438MB (try later)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, 90MB, great for classification

DATA_PATH = "data/setfit_training_data_v2.json"  # Clean hand-written core intents
OUTPUT_DIR = "models/setfit_function_classifier"
TEST_SIZE = 0.15  # 15% for validation (3 samples per function)

# Training hyperparameters
NUM_EPOCHS_BODY = 3        # Epochs for contrastive fine-tuning of the sentence transformer
NUM_EPOCHS_HEAD = 50       # Epochs for the classification head
BATCH_SIZE = 32            # Batch size for contrastive training
NUM_ITERATIONS = 30        # Number of text pairs to generate per class per epoch
LEARNING_RATE = 2e-5       # LR for body fine-tuning

print("=" * 60)
print("SetFit Function Classifier Training")
print("=" * 60)
print(f"Model: {MODEL_NAME}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA available: {torch.cuda.is_available()}")

# ============================================================
# LOAD DATA
# ============================================================
print("\n[1/5] Loading data...")
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Create label mapping
function_names = sorted(data.keys())
label2id = {name: idx for idx, name in enumerate(function_names)}
id2label = {idx: name for name, idx in label2id.items()}

print(f"  Functions: {len(function_names)}")
print(f"  Total samples: {sum(len(v) for v in data.values())}")

# Flatten to texts + labels
all_texts = []
all_labels = []
for func_name, queries in data.items():
    for query in queries:
        all_texts.append(query)
        all_labels.append(label2id[func_name])

print(f"  Flattened: {len(all_texts)} samples, {len(set(all_labels))} classes")

# ============================================================
# TRAIN/VAL SPLIT (stratified)
# ============================================================
print("\n[2/5] Splitting train/validation...")
train_texts, val_texts, train_labels, val_labels = train_test_split(
    all_texts, all_labels,
    test_size=TEST_SIZE,
    random_state=42,
    stratify=all_labels
)

print(f"  Train: {len(train_texts)} samples")
print(f"  Val:   {len(val_texts)} samples")

# Create HuggingFace datasets
train_dataset = Dataset.from_dict({
    "text": train_texts,
    "label": train_labels,
})

val_dataset = Dataset.from_dict({
    "text": val_texts,
    "label": val_labels,
})

# ============================================================
# INITIALIZE MODEL
# ============================================================
print("\n[3/5] Loading SetFit model...")

# Use _from_pretrained with multi_target_strategy for many classes
from sentence_transformers import SentenceTransformer
from setfit.modeling import SetFitHead

# Load the sentence transformer body
model_body = SentenceTransformer(MODEL_NAME)
embedding_dim = model_body.get_sentence_embedding_dimension()

# Create SetFit model with the body and a classification head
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
print(f"  Classification head: {embedding_dim} → {len(function_names)}")

# ============================================================
# TRAINING
# ============================================================
print("\n[4/5] Training...")

# Define metrics
def compute_metrics(y_pred, y_true):
    acc = accuracy_score(y_true, y_pred)
    return {"accuracy": acc}

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    batch_size=BATCH_SIZE,
    num_epochs=NUM_EPOCHS_BODY,          # Contrastive learning epochs
    num_iterations=NUM_ITERATIONS,        # Pairs per class
    body_learning_rate=LEARNING_RATE,
    head_learning_rate=1e-2,              # Classification head LR
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_embedding_loss",
    greater_is_better=False,              # Lower loss is better
    logging_steps=50,
    report_to="none",                     # No wandb/tensorboard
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
# EVALUATION
# ============================================================
print("\n[5/5] Evaluating...")

# Evaluate on validation set
val_predictions = model.predict(val_texts)
if isinstance(val_predictions, torch.Tensor):
    val_predictions = val_predictions.cpu().numpy()

# Debug: check prediction types
print(f"  Prediction type: {type(val_predictions[0])}, sample: {val_predictions[:5]}")
print(f"  Label type: {type(val_labels[0])}, sample: {val_labels[:5]}")

# Ensure both are the same type (convert to int IDs)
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

# Convert to string labels for readable report
val_labels_str = [id2label[int(l)] for l in val_labels_int]
val_preds_str = [id2label.get(int(p), f"UNKNOWN_{p}") for p in val_preds_int]

# Detailed classification report
present_labels = sorted(set(val_labels_str + val_preds_str))
report = classification_report(
    val_labels_str, val_preds_str,
    labels=present_labels,
    output_dict=True,
    zero_division=0
)

# Find worst-performing classes
class_f1 = {name: report[name]['f1-score'] for name in present_labels if name in report and name not in ('accuracy', 'macro avg', 'weighted avg')}
worst = sorted(class_f1.items(), key=lambda x: x[1])[:10]
best = sorted(class_f1.items(), key=lambda x: x[1], reverse=True)[:10]

print(f"\n  Top 10 best classes:")
for name, f1 in best:
    print(f"    {name}: F1={f1:.3f}")

print(f"\n  Top 10 worst classes:")
for name, f1 in worst:
    print(f"    {name}: F1={f1:.3f}")

# Overall metrics
print(f"\n  Macro F1: {report['macro avg']['f1-score']:.4f}")
print(f"  Weighted F1: {report['weighted avg']['f1-score']:.4f}")

# ============================================================
# SAVE MODEL
# ============================================================
print(f"\n  Saving model to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR)

# Save label mapping
label_mapping = {
    "label2id": label2id,
    "id2label": id2label,
    "function_names": function_names,
}
with open(os.path.join(OUTPUT_DIR, "label_mapping.json"), 'w', encoding='utf-8') as f:
    json.dump(label_mapping, f, indent=2, ensure_ascii=False)

print(f"  Model + label mapping saved!")

# ============================================================
# QUICK INFERENCE TEST
# ============================================================
print("\n" + "=" * 60)
print("Quick Inference Test")
print("=" * 60)

test_queries = [
    "I want to book a doctor's appointment for next week",
    "Can you tell me about the side effects of ibuprofen?",
    "I need to return the wheelchair I borrowed",
    "What fitness classes are available tomorrow?",
    "I want to cancel my reservation",
    "Show me my medical test results",
    "I need an ambulance right now!",
    "What's the nutritional value of an apple?",
    "I want to check if my insurance claim was processed",
    "Can you find me a cardiologist nearby?",
]

predictions = model.predict(test_queries)
if isinstance(predictions, torch.Tensor):
    predictions = predictions.cpu().numpy()

for query, pred in zip(test_queries, predictions):
    if isinstance(pred, str):
        func_name = pred
    else:
        func_name = id2label.get(int(pred), f"UNKNOWN_{pred}")
    print(f"  Q: {query[:70]}...")
    print(f"  → {func_name}")
    print()

print("=" * 60)
print("DONE! Model saved to:", OUTPUT_DIR)
print("=" * 60)
