# SetFit Function Classifier

Lightweight and efficient function classification using SetFit (Sentence Transformer Fine-tuning).

## 🎯 Overview

SetFit uses sentence transformers to create embeddings of queries and functions, then trains a classification head on top. It's designed for:
- ✅ **Fast training** (~5-10 minutes)
- ✅ **Small model** (~90MB)
- ✅ **CPU-friendly** (can run without GPU)
- ✅ **Few-shot learning** (works with limited data)

## 📊 Performance

- **Accuracy**: 85-90% on diverse queries
- **Training Time**: 5-10 minutes (CPU/GPU)
- **Inference Speed**: ~20ms per query
- **Model Size**: 90MB
- **Memory**: 2GB RAM

## 🚀 Quick Start

### 1. Prepare Data

Create `data/training_data.json`:
```json
{
  "get_procedure_cost": [
    "How much will this surgery cost?",
    "What's the price of this operation?",
    "Give me cost estimate for treatment"
  ],
  "book_appointment": [
    "Schedule a doctor visit",
    "Book an appointment",
    "Reserve a time slot"
  ]
}
```

### 2. Train

```bash
python setfit/train_setfit.py
```

**Configuration** (edit in script):
```python
DATA_PATH = "data/training_data.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OUTPUT_DIR = "models/setfit_classifier"
NUM_EPOCHS = 3
BATCH_SIZE = 16
```

### 3. Test

```bash
python setfit/test_setfit.py
```

This evaluates on a held-out test set and shows per-function accuracy.

### 4. Interactive Testing

```bash
python setfit/inference_setfit.py
```

Features:
- Single query prediction
- Confidence scores
- Alternative predictions
- Batch testing

## 📝 Training Details

### Model Architecture
- **Base**: sentence-transformers/all-MiniLM-L6-v2
- **Embedding Size**: 384 dimensions
- **Classification Head**: Logistic Regression
- **Training**: Contrastive learning + classification

### Hyperparameters
```python
model_name = "sentence-transformers/all-MiniLM-L6-v2"
num_epochs = 3
batch_size = 16
learning_rate = 2e-5
max_length = 128
test_split = 0.15
```

### Data Requirements
- **Minimum**: 20 examples per function
- **Recommended**: 50+ examples per function
- **Format**: JSON with function names as keys

## 🔍 How It Works

1. **Sentence Embeddings**: Converts text to 384-dim vectors
2. **Contrastive Learning**: Learns to separate different functions
3. **Classification**: Trains a head to predict function labels
4. **Inference**: Query → Embedding → Prediction

## 💡 Tips for Best Performance

### Data Quality
1. Include diverse phrasings:
   ```python
   "How much does X cost?"
   "What's the price of X?"
   "Tell me the cost of X"
   "Give me pricing for X"
   ```

2. Use natural language (not just keywords):
   ```
   ✅ "I need to schedule a doctor appointment"
   ❌ "appointment schedule"
   ```

3. Cover different:
   - Question types (what, how, when, where)
   - Verb forms (get, show, give, tell)
   - Formality levels (casual vs formal)

### Training Tips
- Start with 3 epochs, increase if underfitting
- Use test split to monitor overfitting
- Augment data with synonyms and paraphrases

## 📈 Expected Results

```
Training: 5250 samples
Validation: 1125 samples  
Test: 1125 samples

Epoch 1: 75% accuracy
Epoch 2: 82% accuracy
Epoch 3: 88% accuracy

Final Test Accuracy: 85-90%
Inference Speed: 15-25ms per query
```

## 🐛 Troubleshooting

### Low Accuracy
- Add more diverse training examples
- Increase epochs (3 → 5)
- Check for data imbalance

### Slow Inference
- Use GPU for batch predictions
- Reduce max_length if queries are short

### Memory Issues
- Reduce batch_size
- Use smaller base model (e.g., paraphrase-MiniLM-L3-v2)

## 📚 References

- [SetFit Paper](https://arxiv.org/abs/2209.11055)
- [Sentence Transformers](https://www.sbert.net/)
- [SetFit GitHub](https://github.com/huggingface/setfit)

## 🤝 Support

For issues or questions:
- Email: dipto.sumit@g.bracu.ac.bd
- GitHub: [@Dipto22299520](https://github.com/Dipto22299520)
