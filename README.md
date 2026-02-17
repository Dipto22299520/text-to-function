# Text-to-Function Classification

This project implements two approaches for classifying natural language queries to healthcare function names:

1. **SetFit** - Lightweight sentence transformer-based classifier
2. **Qwen2.5-1.5B Classifier** - Fine-tuned LLM for semantic understanding

## 📋 Project Overview

**Goal**: Map diverse natural language queries to predefined function names, handling semantic variance and paraphrases.

**Example**:
- "How much will this surgery cost?" → `get_procedure_cost`
- "What's the price of this operation?" → `get_procedure_cost`
- "Tell me the estimated cost" → `get_procedure_cost`

## 🚀 Approaches

### 1. SetFit (Branch: `setfit`)
- **Model**: sentence-transformers/all-MiniLM-L6-v2
- **Size**: ~90MB
- **Training Time**: ~5-10 minutes
- **Inference**: ~20ms per query
- **Accuracy**: ~85-90%
- **Best for**: Fast inference, resource-constrained environments

### 2. Qwen Classifier (Branch: `qwen-classifier`)
- **Model**: Qwen2.5-1.5B-Instruct with LoRA
- **Size**: ~3GB (base) + ~18MB (LoRA adapters)
- **Training Time**: ~2-3 hours (RTX 5080)
- **Inference**: ~50ms per query
- **Accuracy**: ~98-99%
- **Best for**: Maximum accuracy, semantic understanding

## 📁 Repository Structure

```
text-to-function/
├── README.md                    # This file
├── requirements.txt             # Dependencies
├── .gitignore                   # Git ignore rules
│
├── setfit/                      # SetFit implementation
│   ├── train_setfit.py         # Training script
│   ├── test_setfit.py          # Evaluation script
│   ├── inference_setfit.py     # Interactive tester
│   └── README.md               # SetFit-specific docs
│
└── qwen-classifier/             # Qwen classifier implementation
    ├── train_qwen_classifier.py # Training script
    ├── test_qwen_classifier.py  # Evaluation script
    ├── interactive_qwen.py      # Interactive tester
    └── README.md                # Qwen-specific docs
```

## 🔧 Setup

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended for Qwen)
- 8GB+ RAM (16GB+ for Qwen training)

### Installation

```bash
# Clone the repository
git clone https://github.com/Dipto22299520/text-to-function.git
cd text-to-function

# Install dependencies
pip install -r requirements.txt
```

## 📊 Data Format

Both approaches expect training data in JSON format:

```json
{
  "function_name_1": [
    "query example 1",
    "query example 2",
    ...
  ],
  "function_name_2": [
    "query example 1",
    "query example 2",
    ...
  ]
}
```

**Note**: Dataset is not included in this repository. Use your own labeled data.

## 🎯 Quick Start

### SetFit Approach

```bash
# Switch to setfit branch
git checkout setfit

# Train
python setfit/train_setfit.py

# Test
python setfit/test_setfit.py

# Interactive testing
python setfit/inference_setfit.py
```

### Qwen Classifier Approach

```bash
# Switch to qwen-classifier branch
git checkout qwen-classifier

# Train
python qwen-classifier/train_qwen_classifier.py

# Test
python qwen-classifier/test_qwen_classifier.py

# Interactive testing
python qwen-classifier/interactive_qwen.py
```

## 📈 Performance Comparison

| Metric | SetFit | Qwen Classifier |
|--------|---------|-----------------|
| **Accuracy** | 85-90% | 98-99% |
| **Model Size** | 90MB | 3GB + 18MB |
| **Training Time** | 5-10 min | 2-3 hours |
| **Inference Speed** | ~20ms | ~50ms |
| **GPU Memory** | 2GB | 8GB+ |
| **Paraphrase Handling** | Good | Excellent |

## 🔍 Key Features

### SetFit
- ✅ Fast training and inference
- ✅ Lightweight (runs on CPU)
- ✅ Few-shot learning capability
- ✅ Good for keyword-based patterns
- ⚠️ Limited semantic understanding

### Qwen Classifier
- ✅ Deep semantic understanding
- ✅ Excellent paraphrase handling
- ✅ High accuracy (98-99%)
- ✅ Handles complex queries
- ⚠️ Requires GPU for training
- ⚠️ Larger model size

## 📝 Training Details

### Data Requirements
- **Minimum**: 20-30 examples per function
- **Recommended**: 50+ examples per function
- **Diversity**: Include paraphrases, synonyms, different phrasings

### Data Quality Tips
1. Hand-write core intents for each function
2. Use templates to generate variations
3. Include different:
   - Verb forms (get, retrieve, show, give)
   - Synonyms (doctor, physician, clinician)
   - Phrasings (questions vs statements)
4. Avoid lazy paraphrases (prefix swaps)

## 🧪 Interactive Testing

Both approaches include interactive testers with:
- Single query prediction
- Confidence scores
- Top-5 alternatives
- Paraphrase comparison mode

**Example Session**:
```bash
Query > How much does this surgery cost?
✓ Predicted: get_procedure_cost
📊 Confidence: 99.2%
⏱  Time: 45ms

Query > compare
Phrasing 1 > What's the price of this operation?
Phrasing 2 > How much do I have to pay?
Phrasing 3 > Give me the cost estimate

✓ CONSISTENT! All mapped to: get_procedure_cost
```

## 🤝 Contributing

This is a research project. For questions or collaboration:
- **Author**: Dipto
- **Email**: dipto.sumit@g.bracu.ac.bd
- **GitHub**: [@Dipto22299520](https://github.com/Dipto22299520)

## Links to mdoel safetensors
- **https://drive.google.com/drive/folders/1ho_OVn40qB3pzHlRuYa0VIPsgNkPqq0u**


[Add your license here]

## 🙏 Acknowledgments

- SetFit: [Intel Labs](https://github.com/huggingface/setfit)
- Qwen2.5: [Alibaba Cloud](https://github.com/QwenLM/Qwen2.5)
- Transformers: [Hugging Face](https://github.com/huggingface/transformers)

## 📚 References

- SetFit: Efficient Few-Shot Learning Without Prompts
- Qwen2.5: Large Language Models with Enhanced Capabilities
- LoRA: Low-Rank Adaptation of Large Language Models

---

**Note**: This repository contains code only. Datasets and trained models are not included due to size and privacy considerations.
