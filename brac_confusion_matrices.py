"""
Confusion Matrices for BRAC SetFit & Qwen Classifiers
======================================================
Generates side-by-side confusion matrices on the same test set (221 samples, 20 classes).
Saves as PNG images + prints accuracy comparison.
"""

import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

# ============================================================
# PATCH: SetFit compatibility with transformers >= 5.0
# ============================================================
import transformers.training_args as _ta
if not hasattr(_ta, "default_logdir"):
    def _default_logdir():
        import datetime, socket
        current_time = datetime.datetime.now().strftime("%b%d_%H-%M-%S")
        return os.path.join("runs", current_time + "_" + socket.gethostname())
    _ta.default_logdir = _default_logdir
    print("[PATCH] Added default_logdir")

# ============================================================
# CONFIG
# ============================================================
DATA_DIR = "brac data/prepared"
TEST_FILE = os.path.join(DATA_DIR, "brac_test.json")
LABEL_MAP_FILE = os.path.join(DATA_DIR, "label_map.json")

SETFIT_MODEL_DIR = "models/brac_setfit_classifier"
QWEN_MODEL_DIR = "models/brac_qwen_classifier"
OUTPUT_DIR = "confusion_matrices"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Load test data + label map
# ============================================================
print("Loading test data...")
with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)
with open(LABEL_MAP_FILE, "r", encoding="utf-8") as f:
    label2id = json.load(f)

id2label = {v: k for k, v in label2id.items()}
num_classes = len(label2id)
class_names = [id2label[i] for i in range(num_classes)]

test_queries = [ex["user"] for ex in test_data]
true_labels = [label2id[ex["target_function"]] for ex in test_data]

print(f"  Test samples: {len(test_queries)}")
print(f"  Classes: {num_classes}")

# Short labels for display (abbreviate long names)
SHORT_NAMES = {
    "get_all_framework_agreement_no_by_item": "get_all_fa_no",
    "get_fa_item_count": "fa_item_count",
    "get_framework_agreement_with_brand_by_item": "get_fa_brand",
    "get_purchase_order_info": "get_po_info",
    "get_requisition_info": "get_req_info",
    "get_requisition_info_with_initiator": "get_req_initiator",
    "get_self_purchase_order_info": "get_self_po",
    "get_self_requisition_info": "get_self_req",
    "get_tender_info": "get_tender",
    "get_total_framework_agreement": "get_total_fa",
    "get_user_info": "get_user",
    "none": "none",
    "query_procurement_guideline": "proc_guideline",
    "query_table_of_authority": "toa",
    "rag_delete_file": "rag_delete",
    "rag_get_stats": "rag_stats",
    "rag_ingest_file": "rag_ingest",
    "rag_list_files": "rag_list",
    "rag_query": "rag_query",
    "web_search": "web_search",
}
short_labels = [SHORT_NAMES.get(name, name) for name in class_names]


def plot_confusion_matrix(cm, labels, title, save_path, accuracy, f1_w, f1_m):
    """Plot a single confusion matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=(16, 14))

    # Normalize for color intensity (row-normalized = recall per class)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)

    # Annotate cells with raw counts
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                color = "white" if cm_norm[i, j] > 0.6 else "black"
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=8, fontweight="bold", color=color)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("True", fontsize=12, fontweight="bold")
    ax.set_title(f"{title}\nAccuracy: {accuracy:.1%}  |  Weighted F1: {f1_w:.4f}  |  Macro F1: {f1_m:.4f}",
                 fontsize=13, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Recall (row-normalized)", shrink=0.8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================
# 1. SetFit predictions
# ============================================================
print("\n" + "=" * 60)
print("SetFit Predictions")
print("=" * 60)

from setfit import SetFitModel

setfit_model = SetFitModel.from_pretrained(SETFIT_MODEL_DIR)
setfit_model.to("cuda" if torch.cuda.is_available() else "cpu")

setfit_preds_raw = setfit_model.predict(test_queries)
# SetFit may return label names (strings) or numeric IDs — handle both
if isinstance(setfit_preds_raw[0], str):
    setfit_preds = [label2id[str(p)] for p in setfit_preds_raw]
else:
    setfit_preds = [int(p) for p in setfit_preds_raw]

setfit_acc = accuracy_score(true_labels, setfit_preds)
setfit_f1w = f1_score(true_labels, setfit_preds, average="weighted")
setfit_f1m = f1_score(true_labels, setfit_preds, average="macro")
print(f"  Accuracy: {setfit_acc:.4f}  |  W-F1: {setfit_f1w:.4f}  |  M-F1: {setfit_f1m:.4f}")

setfit_cm = confusion_matrix(true_labels, setfit_preds, labels=range(num_classes))
plot_confusion_matrix(
    setfit_cm, short_labels,
    "BRAC SetFit Classifier — Confusion Matrix (Test Set)",
    os.path.join(OUTPUT_DIR, "brac_setfit_confusion_matrix.png"),
    setfit_acc, setfit_f1w, setfit_f1m,
)

# Free SetFit memory
del setfit_model
torch.cuda.empty_cache()

# ============================================================
# 2. Qwen predictions
# ============================================================
print("\n" + "=" * 60)
print("Qwen2.5-1.5B Predictions")
print("=" * 60)

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

# Load base model + LoRA adapter
tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_DIR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right"

# Load the base model first, then adapter
base_model_name = "Qwen/Qwen2.5-1.5B-Instruct"
base_model = AutoModelForSequenceClassification.from_pretrained(
    base_model_name,
    num_labels=num_classes,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    pad_token_id=tokenizer.pad_token_id,
)
qwen_model = PeftModel.from_pretrained(base_model, QWEN_MODEL_DIR)
qwen_model.eval()

# Predict in batches
qwen_preds = []
batch_size = 16
for i in range(0, len(test_queries), batch_size):
    batch = test_queries[i : i + batch_size]
    inputs = tokenizer(batch, return_tensors="pt", truncation=True,
                       max_length=128, padding=True)
    inputs = {k: v.to(qwen_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = qwen_model(**inputs).logits
    preds = logits.argmax(dim=-1).cpu().tolist()
    qwen_preds.extend(preds)

qwen_acc = accuracy_score(true_labels, qwen_preds)
qwen_f1w = f1_score(true_labels, qwen_preds, average="weighted")
qwen_f1m = f1_score(true_labels, qwen_preds, average="macro")
print(f"  Accuracy: {qwen_acc:.4f}  |  W-F1: {qwen_f1w:.4f}  |  M-F1: {qwen_f1m:.4f}")

qwen_cm = confusion_matrix(true_labels, qwen_preds, labels=range(num_classes))
plot_confusion_matrix(
    qwen_cm, short_labels,
    "BRAC Qwen2.5-1.5B Classifier — Confusion Matrix (Test Set)",
    os.path.join(OUTPUT_DIR, "brac_qwen_confusion_matrix.png"),
    qwen_acc, qwen_f1w, qwen_f1m,
)

# ============================================================
# 3. Side-by-side comparison plot
# ============================================================
print("\n" + "=" * 60)
print("Side-by-Side Comparison")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(32, 14))

for ax, cm, model_name, acc, f1w, f1m in [
    (axes[0], setfit_cm, "SetFit (MiniLM-L6-v2, 90MB)", setfit_acc, setfit_f1w, setfit_f1m),
    (axes[1], qwen_cm, "Qwen2.5-1.5B + LoRA", qwen_acc, qwen_f1w, qwen_f1m),
]:
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                color = "white" if cm_norm[i, j] > 0.6 else "black"
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=7, fontweight="bold", color=color)

    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=55, ha="right", fontsize=7)
    ax.set_yticklabels(short_labels, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=11, fontweight="bold")
    ax.set_ylabel("True", fontsize=11, fontweight="bold")
    ax.set_title(f"{model_name}\nAcc: {acc:.1%}  |  W-F1: {f1w:.4f}  |  M-F1: {f1m:.4f}",
                 fontsize=12, fontweight="bold")

fig.colorbar(im, ax=axes, label="Recall", shrink=0.6)
fig.suptitle("BRAC Tool Classification — Confusion Matrix Comparison (Test Set, 221 samples, 20 classes)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "brac_comparison_confusion_matrix.png")
plt.savefig(save_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"  Saved: {save_path}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"{'Model':<30} {'Accuracy':>10} {'W-F1':>10} {'M-F1':>10} {'Errors':>8}")
print("-" * 70)
print(f"{'SetFit (MiniLM-L6-v2)':<30} {setfit_acc:>10.4f} {setfit_f1w:>10.4f} {setfit_f1m:>10.4f} {sum(1 for t,p in zip(true_labels,setfit_preds) if t!=p):>8}")
print(f"{'Qwen2.5-1.5B + LoRA':<30} {qwen_acc:>10.4f} {qwen_f1w:>10.4f} {qwen_f1m:>10.4f} {sum(1 for t,p in zip(true_labels,qwen_preds) if t!=p):>8}")
print()
print(f"Output files:")
print(f"  1. {OUTPUT_DIR}/brac_setfit_confusion_matrix.png")
print(f"  2. {OUTPUT_DIR}/brac_qwen_confusion_matrix.png")
print(f"  3. {OUTPUT_DIR}/brac_comparison_confusion_matrix.png")
print("=" * 60)
