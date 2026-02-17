"""
Train Qwen2.5-1.5B for BRAC Tool CLASSIFICATION
=================================================
Uses AutoModelForSequenceClassification + LoRA (TaskType.SEQ_CLS)
on the prepared BRAC dataset (20 classes, cleaned, with none + hard confusion).

Loads pre-split train/val/test from brac data/prepared/.
"""

import json
import os
import time
import torch
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ============================================================
# CONFIG
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "models/brac_qwen_classifier"

DATA_DIR = "brac data/prepared"
TRAIN_FILE = os.path.join(DATA_DIR, "brac_train.json")
VAL_FILE   = os.path.join(DATA_DIR, "brac_val.json")
TEST_FILE  = os.path.join(DATA_DIR, "brac_test.json")
LABEL_MAP_FILE = os.path.join(DATA_DIR, "label_map.json")

MAX_LENGTH = 128
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4   # Effective batch = 32
LEARNING_RATE = 2e-4
NUM_EPOCHS = 15
LORA_R = 16
LORA_ALPHA = 32


def load_prepared_data():
    """Load the already-split BRAC dataset."""
    print("\n[1/6] Loading prepared BRAC data...")

    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    with open(VAL_FILE, "r", encoding="utf-8") as f:
        val_raw = json.load(f)
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_raw = json.load(f)
    with open(LABEL_MAP_FILE, "r", encoding="utf-8") as f:
        label2id = json.load(f)

    id2label = {str(v): k for k, v in label2id.items()}

    def to_dataset(raw):
        texts = [ex["user"] for ex in raw]
        labels = [label2id[ex["target_function"]] for ex in raw]
        return Dataset.from_dict({"text": texts, "label": labels})

    train_ds = to_dataset(train_raw)
    val_ds   = to_dataset(val_raw)
    test_ds  = to_dataset(test_raw)

    # Class distribution check
    from collections import Counter
    train_dist = Counter([ex["target_function"] for ex in train_raw])
    print(f"  Functions: {len(label2id)}")
    print(f"  Train: {len(train_ds)}  |  Val: {len(val_ds)}  |  Test: {len(test_ds)}")
    print(f"  Smallest class in train: {min(train_dist.values())} ({min(train_dist, key=train_dist.get)})")
    print(f"  Largest  class in train: {max(train_dist.values())} ({max(train_dist, key=train_dist.get)})")

    return train_ds, val_ds, test_ds, label2id, id2label


def setup_model_and_tokenizer(num_labels, label2id, id2label):
    """Load Qwen for SEQUENCE CLASSIFICATION with LoRA."""
    print("\n[2/6] Loading Qwen2.5-1.5B for classification...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # Pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    # Classification model (NOT CausalLM!)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        pad_token_id=tokenizer.pad_token_id,
    )

    # LoRA for classification
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())

    print(f"  Task: SEQUENCE CLASSIFICATION")
    print(f"  Num labels: {num_labels}")
    print(f"  LoRA r={LORA_R}, alpha={LORA_ALPHA}")
    print(f"  Trainable: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")

    return model, tokenizer


def tokenize_fn(examples, tokenizer):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.argmax(preds, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def main():
    print("=" * 60)
    print("BRAC Qwen2.5-1.5B Tool Classifier Training")
    print("=" * 60)

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu}  |  VRAM: {vram:.1f} GB")
    else:
        print("WARNING: No GPU detected, training will be slow!")

    t0 = time.time()

    # ── 1. Data ──────────────────────────────────────────────
    train_ds, val_ds, test_ds, label2id, id2label = load_prepared_data()

    # ── 2. Model ─────────────────────────────────────────────
    model, tokenizer = setup_model_and_tokenizer(
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )

    # ── 3. Tokenize ──────────────────────────────────────────
    print("\n[3/6] Tokenizing datasets...")
    train_ds = train_ds.map(lambda x: tokenize_fn(x, tokenizer), batched=True, remove_columns=["text"])
    val_ds   = val_ds.map(lambda x: tokenize_fn(x, tokenizer),   batched=True, remove_columns=["text"])
    test_ds_tok = test_ds.map(lambda x: tokenize_fn(x, tokenizer), batched=True, remove_columns=["text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ── 4. Training args ─────────────────────────────────────
    print("\n[4/6] Setting up training...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        bf16=True,
        report_to="none",
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # ── 5. Train ──────────────────────────────────────────────
    print("\n[5/6] Training started — Classification mode")
    print("=" * 60)
    trainer.train()

    # ── 6. Evaluate & Save ────────────────────────────────────
    print("\n[6/6] Evaluating on test set...")

    predictions = trainer.predict(test_ds_tok)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids

    acc  = accuracy_score(true_labels, pred_labels)
    f1_w = f1_score(true_labels, pred_labels, average="weighted")
    f1_m = f1_score(true_labels, pred_labels, average="macro")

    print(f"\n  Test Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
    print(f"  Weighted F1:    {f1_w:.4f}")
    print(f"  Macro F1:       {f1_m:.4f}")

    # Full report
    target_names = [id2label[str(i)] for i in range(len(id2label))]
    report = classification_report(true_labels, pred_labels, target_names=target_names, digits=2)
    print(f"\n  Classification Report:\n{report}")

    # Show misclassifications
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_raw = json.load(f)

    misclassified = []
    for i, (t, p) in enumerate(zip(true_labels, pred_labels)):
        if t != p:
            misclassified.append({
                "query": test_raw[i]["user"],
                "true": id2label[str(t)],
                "pred": id2label[str(p)],
            })

    if misclassified:
        print(f"  Misclassified ({len(misclassified)}):")
        for m in misclassified:
            print(f"    Q: {m['query']}")
            print(f"    True: {m['true']}  |  Pred: {m['pred']}")
            print()
    else:
        print("  🎉 Zero misclassifications on test set!")

    # Save model
    print(f"\n  Saving model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(os.path.join(OUTPUT_DIR, "label_mapping.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

    # ── Quick inference test ──────────────────────────────────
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

    model.eval()
    for q in test_queries:
        inputs = tokenizer(q, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        pred_id = logits.argmax(dim=-1).item()
        pred_label = id2label[str(pred_id)]
        conf = torch.softmax(logits, dim=-1).max().item()
        print(f"  Q: {q}")
        print(f"  -> {pred_label}  (conf: {conf:.3f})")
        print()

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"DONE! Model saved to: {OUTPUT_DIR}")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 60)


if __name__ == "__main__":
    main()
