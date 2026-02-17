# Qwen2.5-1.5B Function Classifier

Deep semantic understanding using fine-tuned Qwen2.5-1.5B-Instruct with LoRA for high-accuracy function classification.

## 🎯 Overview

This approach fine-tunes Qwen2.5-1.5B-Instruct as a **classification model** (not generation) to achieve deep semantic understanding:
- ✅ **High accuracy** (98-99%)
- ✅ **Semantic understanding** (handles paraphrases excellently)
- ✅ **LoRA efficient** (only trains 0.3% of parameters)
- ✅ **Confident predictions** with probability scores

## 📊 Performance

- **Accuracy**: 98-99% on diverse queries
- **Training Time**: 2-3 hours (RTX 5080)
- **Inference Speed**: ~50ms per query
- **Model Size**: 3GB (base) + 18MB (LoRA adapters)
- **Memory**: 8GB+ VRAM for training, 6GB for inference

## 🚀 Quick Start

### 1. Prepare Data

Create `data/training_data.json`:
```json
{
  "get_procedure_cost": [
    "How much will this surgery cost?",
    "What's the price of this operation?",
    "What would it take to pay for this procedure?"
  ],
  "book_appointment": [
    "Schedule a doctor visit",
    "Book an appointment with physician",
    "I need to reserve a consultation time"
  ]
}
```

### 2. Train

```bash
python qwen-classifier/train_qwen_classifier.py
```

**Configuration** (edit in script):
```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "models/qwen_classifier_v2"
DATA_PATH = "data/training_data.json"

# Training
NUM_EPOCHS = 3
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4  # Effective batch = 32
LEARNING_RATE = 2e-4

# LoRA
LORA_R = 16
LORA_ALPHA = 32
```

### 3. Test

```bash
python qwen-classifier/test_qwen_classifier.py
```

Outputs:
- Overall accuracy
- Per-function performance
- Sample errors
- Average inference time

### 4. Interactive Testing

```bash
python qwen-classifier/interactive_qwen.py
```

**Features**:
- ✨ Single query prediction with confidence
- ✨ Top-5 alternatives
- ✨ **Compare mode** - Test multiple phrasings
- ✨ Color-coded confidence scores

**Example**:
```bash
Query > compare
Phrasing 1 > How much does this surgery cost?
Phrasing 2 > What's the price of this operation?
Phrasing 3 > Give me the cost estimate

✓ CONSISTENT! All mapped to: get_procedure_cost
✓ Average confidence: 99.3%
```

## 📝 Training Details

### Model Architecture
- **Base**: Qwen2.5-1.5B-Instruct (1.5B parameters)
- **Task**: Sequence Classification (150 labels)
- **Method**: LoRA (Low-Rank Adaptation)
- **Trainable**: 4.6M params (0.3% of total)

### LoRA Configuration
```python
task_type = TaskType.SEQ_CLS  # Classification!
r = 16                        # Rank
alpha = 32                    # Scaling factor
dropout = 0.05
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
```

### Training Configuration
```python
# Data split
train: 70% (5,250 samples)
val:   15% (1,125 samples)  
test:  15% (1,125 samples)  # Stratified

# Training
batch_size = 8
gradient_accumulation = 4  # Effective = 32
learning_rate = 2e-4
epochs = 3
optimizer = AdamW
scheduler = cosine
warmup_ratio = 0.1
precision = BF16
```

### Training Progress
```
Epoch 1: 88.8% validation accuracy
Epoch 2: 98.2% validation accuracy  
Epoch 3: 98.8% validation accuracy

Final Test: 98.5% accuracy
```

## 🔍 How It Works

### Why Classification (not Generation)?

❌ **Generation Approach** (wrong):
```python
# Model generates function name as text
Query: "How much does surgery cost?"
Output: "g-e-t-_-p-r-o-c-e-d-u-r-e-_-c-o-s-t"  # Character by character
```
- Brittle, keyword-based
- No semantic understanding
- Spelling errors = wrong function

✅ **Classification Approach** (correct):
```python
# Model classifies among fixed labels
Query: "How much does surgery cost?"
Logits: [0.01, 0.02, ..., 0.96, ..., 0.00]  # 150 probabilities
Prediction: get_procedure_cost (96% confidence)
```
- Learns semantic patterns
- Maps diverse phrasings to same function
- Confidence scores
- Robust to paraphrases

### Inference Pipeline
```
Input Query
    ↓
Tokenization (max 128 tokens)
    ↓
Qwen2.5 Encoder (semantic understanding)
    ↓
Classification Head (150 logits)
    ↓
Softmax (probabilities)
    ↓
argmax → Function Name + Confidence
```

## 💡 Key Advantages

### 1. Semantic Understanding
```python
# All map to get_procedure_cost:
"How much will this surgery cost?"       # 99.6%
"What's the price of this operation?"     # 99.2%
"What would it take me to pay for this?" # 98.8%
"Give me the estimated cost"             # 99.1%
```

### 2. Handles Paraphrases
- Different verb forms: get/show/give/tell
- Synonyms: doctor/physician/clinician
- Various structures: questions/statements/commands

### 3. Confidence Scores
```python
{
  "function": "get_procedure_cost",
  "confidence": 0.996  # Very confident!
}
```

## 📈 Expected Results

### Training
```
Total: 7,500 examples (150 functions × 50 queries each)
Train: 5,250 (70%)
Val:   1,125 (15%)
Test:  1,125 (15%)

Training Time: ~2-3 hours (RTX 5080)
VRAM Usage: ~10GB during training
```

### Testing
```
Test Accuracy: 98.5%
Avg Confidence: 97.2%
Inference Speed: ~50ms per query
Memory: 6GB VRAM
```

### Per-Function Performance
```
Best Functions: 100% accuracy (perfect classification)
Average: 98.5% accuracy
Worst: 90-95% (usually ambiguous cases)
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size
BATCH_SIZE = 4  # Instead of 8
GRADIENT_ACCUMULATION = 8  # Keep effective batch = 32
```

### FP16 Gradient Error
```python
# Use BF16 (already set in code)
bf16 = True  # Not fp16
torch_dtype = torch.bfloat16
```

### Slow Training
- Check GPU utilization (`nvidia-smi`)
- Ensure CUDA 12.x installed
- Use gradient accumulation for larger effective batch

### Low Accuracy
- Add more diverse training data
- Increase epochs (3 → 5)
- Check for data quality issues

## 🎯 Best Practices

### Data Quality
1. **Hand-write core intents** for each function
2. **Generate variations** with templates
3. **Mix patterns**:
   - Action-type: "get the patient info"
   - Sentence-type: "I need to see patient details"
4. **Avoid duplicates** across functions

### Training Tips
- Start with 3 epochs
- Monitor validation accuracy
- Use stratified splits
- Save best model (not last)

### Inference Tips
- Batch queries for speed
- Use confidence thresholds (e.g., > 90%)
- Log low-confidence predictions
- Fallback to alternatives if needed

## 📚 Technical Details

### Why LoRA?
- Trains only 0.3% of parameters (4.6M / 1.5B)
- 100x faster than full fine-tuning
- Same or better performance
- Modular (can swap adapters)

### Why Qwen2.5?
- Excellent multilingual support
- Strong instruction following
- Efficient architecture
- Open source (Apache 2.0)

### Why Sequence Classification?
- Fixed output space (150 labels)
- Confidence scores (softmax probabilities)
- Faster inference (no generation)
- Better accuracy (direct optimization)

## 📊 Comparison with SetFit

| Metric | SetFit | Qwen Classifier |
|--------|---------|-----------------|
| Accuracy | 85-90% | **98-99%** |
| Training Time | 5-10 min | 2-3 hours |
| Inference | 20ms | 50ms |
| Model Size | 90MB | 3GB + 18MB |
| GPU Memory | 2GB | 8GB+ |
| Paraphrases | Good | **Excellent** |
| Deployment | **CPU OK** | GPU recommended |

**When to use Qwen**:
- ✅ Maximum accuracy required
- ✅ Complex semantic understanding needed
- ✅ GPU available
- ✅ Paraphrases and ambiguous queries common

**When to use SetFit**:
- ✅ Fast deployment needed
- ✅ CPU-only environment
- ✅ Smaller model preferred
- ✅ 85-90% accuracy sufficient

## 🤝 Support

For issues or questions:
- Email: dipto.sumit@g.bracu.ac.bd
- GitHub: [@Dipto22299520](https://github.com/Dipto22299520)

## 📚 References

- [Qwen2.5 Technical Report](https://arxiv.org/abs/2309.16609)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Sequence Classification Guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)
