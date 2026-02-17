"""
Train Qwen2.5-1.5B for CLASSIFICATION (not generation)
This trains the model to understand semantic variance in queries
and map them to the correct function through classification, not generation.
"""

import json
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "models/qwen_classifier_v2"
DATA_PATH = "data/setfit_training_data_v2.json"
MAX_LENGTH = 128
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 15
LORA_R = 16
LORA_ALPHA = 32

def load_and_prepare_data():
    """Load data and prepare for CLASSIFICATION"""
    print("📁 Loading training data...")
    
    with open(DATA_PATH, 'r') as f:
        data = json.load(f)
    
    # Create examples with labels
    examples = []
    function_names = sorted(list(data.keys()))
    
    # Create label mapping
    label2id = {func: idx for idx, func in enumerate(function_names)}
    id2label = {idx: func for func, idx in label2id.items()}
    
    print(f"✓ Found {len(function_names)} unique functions")
    
    # Flatten the data structure
    for function_name, queries in data.items():
        label_id = label2id[function_name]
        for query in queries:
            examples.append({
                "text": query,
                "label": label_id,
                "function_name": function_name
            })
    
    print(f"✓ Total examples: {len(examples)}")
    
    # Stratified split
    texts = [ex["text"] for ex in examples]
    labels = [ex["label"] for ex in examples]
    functions = [ex["function_name"] for ex in examples]
    
    # Split into train/val/test (70/15/15)
    train_texts, temp_texts, train_labels, temp_labels, train_funcs, temp_funcs = train_test_split(
        texts, labels, functions,
        test_size=0.3,
        random_state=42,
        stratify=labels
    )
    
    val_texts, test_texts, val_labels, test_labels, val_funcs, test_funcs = train_test_split(
        temp_texts, temp_labels, temp_funcs,
        test_size=0.5,
        random_state=42,
        stratify=temp_labels
    )
    
    # Create datasets
    train_dataset = Dataset.from_dict({
        "text": train_texts,
        "label": train_labels
    })
    
    val_dataset = Dataset.from_dict({
        "text": val_texts,
        "label": val_labels
    })
    
    test_dataset = Dataset.from_dict({
        "text": test_texts,
        "label": test_labels
    })
    
    # Save test set
    test_data = [
        {"query": text, "function": func, "label": label}
        for text, func, label in zip(test_texts, test_funcs, test_labels)
    ]
    
    with open("data/qwen_classifier_test_set.json", 'w') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"\n📊 Data Split:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    print(f"   Test:  {len(test_dataset)} samples")
    print(f"   Test set saved to: data/qwen_classifier_test_set.json")
    
    return train_dataset, val_dataset, test_dataset, label2id, id2label

def setup_model_and_tokenizer(num_labels, label2id, id2label):
    """Setup model for SEQUENCE CLASSIFICATION"""
    print("\n🔧 Loading Qwen2.5-1.5B for classification...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    
    # Add pad token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Ensure padding side is correct for classification
    tokenizer.padding_side = "right"
    
    # Load model for CLASSIFICATION (not causal LM!)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        torch_dtype=torch.bfloat16,  # BF16 for RTX 5080
        device_map="auto",
        trust_remote_code=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    
    # LoRA configuration for classification
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # Classification task!
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print(f"\n✅ Model setup:")
    print(f"   Task: SEQUENCE CLASSIFICATION")
    print(f"   Num labels: {num_labels}")
    print(f"   Trainable params: {trainable:,}")
    print(f"   Total params: {total:,}")
    print(f"   Trainable %: {100 * trainable / total:.2f}%")
    
    return model, tokenizer

def tokenize_function(examples, tokenizer):
    """Tokenize text for classification"""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,  # Dynamic padding is more efficient
    )

def compute_metrics(eval_pred):
    """Compute accuracy and F1 score"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1
    }

def main():
    print("\n" + "="*80)
    print("QWEN FUNCTION CLASSIFIER - CLASSIFICATION TRAINING (V2)")
    print("Training for semantic understanding, not text generation!")
    print("="*80)
    
    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n🎮 GPU: {gpu_name}")
        print(f"💾 VRAM: {gpu_memory:.1f} GB")
    
    # Load data
    train_dataset, val_dataset, test_dataset, label2id, id2label = load_and_prepare_data()
    
    # Setup model
    model, tokenizer = setup_model_and_tokenizer(
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label
    )
    
    # Tokenize datasets
    print("\n📝 Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    
    # Data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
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
        bf16=True,  # BF16 for RTX 5080
        report_to="none",
        save_total_limit=2,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print("\n🏋️ TRAINING STARTED - Classification Mode")
    print("="*80)
    
    trainer.train()
    
    # Save
    print("\n💾 Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # Save label mapping
    with open(f"{OUTPUT_DIR}/label_mapping.json", 'w') as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"📁 Model saved to: {OUTPUT_DIR}")
    print(f"📊 Label mapping saved")
    print(f"🎯 Model trained for SEMANTIC CLASSIFICATION")
    print(f"💡 Now it understands intent, not just keywords!")

if __name__ == "__main__":
    main()
