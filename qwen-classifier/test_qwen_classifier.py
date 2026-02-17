"""
Test the Qwen classifier (v2 - classification model)
"""

import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm
import time
from collections import defaultdict

MODEL_PATH = "models/qwen_classifier_v2"
BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TEST_DATA_PATH = "data/qwen_classifier_test_set.json"

def main():
    print("="*80)
    print("QWEN CLASSIFIER V2 - TEST EVALUATION")
    print("="*80)
    
    # Load label mapping first
    print("\n📋 Loading label mapping...")
    with open(f"{MODEL_PATH}/label_mapping.json", 'r') as f:
        label_mapping = json.load(f)
    label2id = {k: int(v) for k, v in label_mapping["label2id"].items()}
    id2label = {int(k): v for k, v in label_mapping["id2label"].items()}
    num_labels = len(id2label)
    print(f"✓ {num_labels} classes loaded")
    
    # Load model
    print("\n🔧 Loading base model + LoRA adapters...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # Load base model with classification head
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model.eval()
    
    print(f"✓ Model loaded with {num_labels} classes")
    
    # Load test data
    print(f"\n📁 Loading test data...")
    with open(TEST_DATA_PATH, 'r') as f:
        test_data = json.load(f)
    print(f"✓ Loaded {len(test_data)} test samples")
    
    # Test
    print("\n🧪 Evaluating...")
    correct = 0
    total = len(test_data)
    function_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    errors = []
    
    start_time = time.time()
    
    for item in tqdm(test_data, desc="Testing"):
        query = item["query"]
        true_function = item["function"]
        
        # Tokenize
        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_label = torch.argmax(outputs.logits, dim=-1).item()
            predicted_function = id2label[predicted_label]
        
        # Check
        function_stats[true_function]["total"] += 1
        
        if predicted_function == true_function:
            correct += 1
            function_stats[true_function]["correct"] += 1
        else:
            if len(errors) < 20:
                errors.append({
                    "query": query,
                    "true": true_function,
                    "predicted": predicted_function
                })
    
    elapsed = time.time() - start_time
    
    # Results
    accuracy = correct / total
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"\n✓ Overall Accuracy: {correct}/{total} = {accuracy*100:.2f}%")
    print(f"⏱  Total Time: {elapsed:.2f}s")
    print(f"⏱  Avg per query: {elapsed/total*1000:.2f}ms")
    
    # Per-function
    print(f"\n{'-'*80}")
    print("WORST PERFORMING FUNCTIONS")
    print(f"{'-'*80}")
    
    sorted_funcs = sorted(
        function_stats.items(),
        key=lambda x: x[1]["correct"] / x[1]["total"]
    )
    
    for func, stats in sorted_funcs[:10]:
        acc = stats["correct"] / stats["total"]
        print(f"  {func}: {stats['correct']}/{stats['total']} = {acc*100:.1f}%")
    
    # Errors
    print(f"\n{'-'*80}")
    print("SAMPLE ERRORS")
    print(f"{'-'*80}")
    
    for err in errors[:10]:
        print(f"\nQuery: {err['query']}")
        print(f"True: {err['true']}")
        print(f"Predicted: {err['predicted']} ✗")
    
    print(f"\n{'='*80}\n")

if __name__ == "__main__":
    main()
