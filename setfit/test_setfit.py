"""
Evaluate the trained SetFit model (load from checkpoint, fit head, evaluate, save).
The contrastive embedding training already completed (14,346 steps, 3 epochs).
This script loads the fine-tuned sentence transformer, fits the classification head,
runs evaluation, and saves the final model.
"""

import os, sys, json, time
import numpy as np

# Patch for transformers 5.x compatibility
import transformers.training_args
if not hasattr(transformers.training_args, 'default_logdir'):
    import tempfile
    def default_logdir():
        import socket
        from datetime import datetime
        current_time = datetime.now().strftime("%b%d_%H-%M-%S")
        return os.path.join("runs", current_time + "_" + socket.gethostname())
    transformers.training_args.default_logdir = default_logdir
    print("[PATCH] Added default_logdir to transformers.training_args")

import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from setfit import SetFitModel
from setfit.modeling import SetFitHead
from datasets import Dataset

# ============================================================
# CONFIG
# ============================================================
CHECKPOINT_DIR = "models/setfit_function_classifier/checkpoint-14346"
OUTPUT_DIR = "models/setfit_function_classifier"
DATA_FILE = "data/setfit_training_data.json"
TEST_SIZE = 0.15

print("=" * 60)
print("SetFit Model Evaluation (from checkpoint)")
print("=" * 60)

# ============================================================
# LOAD DATA (same split as training)
# ============================================================
print("\n[1/4] Loading data...")
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

function_names = sorted(data.keys())
label2id = {name: idx for idx, name in enumerate(function_names)}
id2label = {idx: name for name, idx in label2id.items()}

all_texts = []
all_labels = []
for func_name, queries in data.items():
    for query in queries:
        all_texts.append(query)
        all_labels.append(label2id[func_name])

print(f"  Total: {len(all_texts)} samples, {len(function_names)} classes")

# Same split with same random_state to get identical val set
train_texts, val_texts, train_labels, val_labels = train_test_split(
    all_texts, all_labels,
    test_size=TEST_SIZE,
    random_state=42,
    stratify=all_labels
)
print(f"  Train: {len(train_texts)} | Val: {len(val_texts)}")

# ============================================================
# LOAD FINE-TUNED MODEL FROM CHECKPOINT
# ============================================================
print("\n[2/4] Loading fine-tuned model from checkpoint...")

# Load the fine-tuned sentence transformer body
model_body = SentenceTransformer(CHECKPOINT_DIR)
embedding_dim = model_body.get_sentence_embedding_dimension()
print(f"  Loaded body from: {CHECKPOINT_DIR}")
print(f"  Embedding dim: {embedding_dim}")

# Create SetFit model with classification head
model = SetFitModel(
    model_body=model_body,
    model_head=SetFitHead(
        in_features=embedding_dim,
        out_features=len(function_names),
        multitarget=False,
    ),
)
model.to("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device: {model.device}")

# ============================================================
# FIT CLASSIFICATION HEAD
# ============================================================
print("\n[3/4] Fitting classification head on training embeddings...")

# Create training dataset for head fitting
train_dataset = Dataset.from_dict({
    "text": train_texts,
    "label": train_labels,
})

# Encode all training texts with the fine-tuned body
start = time.time()

# Get embeddings for training data
train_embeddings = model.model_body.encode(train_texts, show_progress_bar=True, convert_to_tensor=True)

# Fit the head using sklearn-style logistic regression head
# SetFit normally does this internally, but since we loaded from checkpoint, 
# we need to do it manually
from torch.utils.data import DataLoader, TensorDataset

train_labels_tensor = torch.tensor(train_labels, dtype=torch.long)

# Train the head
model.model_head.to(model.device)
train_embeddings = train_embeddings.to(model.device)
train_labels_tensor = train_labels_tensor.to(model.device)

# Use simple training loop for the head
optimizer = torch.optim.Adam(model.model_head.parameters(), lr=1e-2)
loss_fn = torch.nn.CrossEntropyLoss()

dataset = TensorDataset(train_embeddings, train_labels_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

model.model_head.train()
for epoch in range(50):  # Train head for 50 epochs (it's just a linear layer)
    total_loss = 0
    for batch_emb, batch_lab in loader:
        optimizer.zero_grad()
        logits = model.model_head(batch_emb)
        # Handle various output types from SetFitHead
        if isinstance(logits, dict):
            logits = logits.get("logits", logits.get("prediction", None))
        elif isinstance(logits, tuple):
            logits = logits[0]  # First element is logits
        loss = loss_fn(logits, batch_lab)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"    Head epoch {epoch+1}/50, loss: {total_loss/len(loader):.4f}")

head_time = time.time() - start
print(f"  Head training done in {head_time:.1f}s")

# ============================================================
# EVALUATE
# ============================================================
print("\n[4/4] Evaluating on validation set...")

model.model_head.eval()
val_embeddings = model.model_body.encode(val_texts, show_progress_bar=True, convert_to_tensor=True)
val_embeddings = val_embeddings.to(model.device)

with torch.no_grad():
    val_logits = model.model_head(val_embeddings)
    if isinstance(val_logits, dict):
        val_logits = val_logits.get("logits", val_logits.get("prediction", None))
    elif isinstance(val_logits, tuple):
        val_logits = val_logits[0]
    val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()

val_labels_arr = np.array(val_labels)

val_accuracy = accuracy_score(val_labels_arr, val_preds)
print(f"\n  Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.1f}%)")

# Convert to strings for readable report
val_labels_str = [id2label[l] for l in val_labels_arr]
val_preds_str = [id2label[int(p)] for p in val_preds]

present_labels = sorted(set(val_labels_str + val_preds_str))
report = classification_report(
    val_labels_str, val_preds_str,
    labels=present_labels,
    output_dict=True,
    zero_division=0
)

# Find best/worst classes
class_f1 = {name: report[name]['f1-score'] for name in present_labels 
            if name in report and name not in ('accuracy', 'macro avg', 'weighted avg')}
worst = sorted(class_f1.items(), key=lambda x: x[1])[:10]
best = sorted(class_f1.items(), key=lambda x: x[1], reverse=True)[:10]

print(f"\n  Top 10 best classes:")
for name, f1 in best:
    print(f"    {name}: F1={f1:.3f}")

print(f"\n  Top 10 worst classes:")
for name, f1 in worst:
    print(f"    {name}: F1={f1:.3f}")

print(f"\n  Macro F1: {report['macro avg']['f1-score']:.4f}")
print(f"  Weighted F1: {report['weighted avg']['f1-score']:.4f}")

# ============================================================
# SAVE FINAL MODEL
# ============================================================
print(f"\n  Saving final model to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR)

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

# Encode and predict
test_embeddings = model.model_body.encode(test_queries, convert_to_tensor=True).to(model.device)
with torch.no_grad():
    test_logits = model.model_head(test_embeddings)
    if isinstance(test_logits, dict):
        test_logits = test_logits.get("logits", test_logits.get("prediction", None))
    elif isinstance(test_logits, tuple):
        test_logits = test_logits[0]
    test_preds = torch.argmax(test_logits, dim=-1).cpu().numpy()

for query, pred in zip(test_queries, test_preds):
    func_name = id2label[int(pred)]
    print(f"  Q: {query[:70]}...")
    print(f"  → {func_name}")
    print()

print("=" * 60)
print("DONE! Model saved to:", OUTPUT_DIR)
print("=" * 60)
