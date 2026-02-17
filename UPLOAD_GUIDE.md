# GitHub Upload Plan - Text-to-Function Project

## 📋 Repository Structure

**Repository**: https://github.com/Dipto22299520/text-to-function

### Branch Organization

```
text-to-function/
│
├── main (branch)
│   ├── README.md              # Project overview
│   ├── requirements.txt       # Dependencies
│   ├── .gitignore            # Ignore data/models/results
│   └── UPLOAD_GUIDE.md       # This file
│
├── setfit (branch)
│   └── setfit/
│       ├── train_setfit.py
│       ├── test_setfit.py
│       └── README.md          # SetFit docs
│
└── qwen-classifier (branch)
    └── qwen-classifier/
        ├── train_qwen_classifier.py
        ├── test_qwen_classifier.py
        ├── interactive_qwen.py
        └── README.md           # Qwen docs
```

## 🚀 Upload Steps

### Option 1: Automated (Recommended)

```powershell
# 1. Setup Git and create branches
.\git_setup.ps1

# 2. Push all branches to GitHub
.\git_push.ps1
```

### Option 2: Manual

```powershell
# 1. Configure Git
git config user.name "Dipto22299520"
git config user.email "dipto.sumit@g.bracu.ac.bd"

# 2. Initialize and add remote
git init
git remote add origin https://github.com/Dipto22299520/text-to-function.git

# 3. Create and push MAIN branch
git checkout -b main
git add .gitignore README.md requirements.txt UPLOAD_GUIDE.md
git commit -m "Initial commit: Project structure and documentation"
git push -u origin main

# 4. Create and push SETFIT branch
git checkout -b setfit
git add setfit/
git commit -m "Add SetFit implementation"
git push -u origin setfit

# 5. Create and push QWEN-CLASSIFIER branch
git checkout -b qwen-classifier
git add qwen-classifier/
git commit -m "Add Qwen2.5-1.5B classifier implementation"
git push -u origin qwen-classifier

# 6. Return to main
git checkout main
```

## 📁 What Gets Uploaded

### Included (Code Only)
✅ Python scripts (.py files)
✅ Documentation (README.md files)
✅ Requirements (requirements.txt)
✅ Configuration (.gitignore)

### Excluded (via .gitignore)
❌ Data files (data/*.json)
❌ Model checkpoints (models/)
❌ Training results (results/)
❌ Logs and cache (__pycache__, *.pyc)

## 👥 For Your Supervisor

### Access Instructions

**Repository URL**: https://github.com/Dipto22299520/text-to-function

### View Branches:

1. **Main Branch** (Overview):
   - https://github.com/Dipto22299520/text-to-function/tree/main
   - Contains: Project README, requirements, structure

2. **SetFit Branch** (Lightweight Approach):
   - https://github.com/Dipto22299520/text-to-function/tree/setfit
   - Contains: SetFit implementation + docs

3. **Qwen Classifier Branch** (LLM Approach):
   - https://github.com/Dipto22299520/text-to-function/tree/qwen-classifier
   - Contains: Qwen classifier implementation + docs

### Clone Instructions for Supervisor:

```bash
# Clone entire repository
git clone https://github.com/Dipto22299520/text-to-function.git
cd text-to-function

# View main branch (default)
# Contains overview and documentation

# Switch to SetFit branch
git checkout setfit

# Switch to Qwen classifier branch
git checkout qwen-classifier

# Or clone specific branch only
git clone -b setfit https://github.com/Dipto22299520/text-to-function.git
```

## 📊 Comparison Table (for Supervisor)

| Aspect | SetFit | Qwen Classifier |
|--------|---------|-----------------|
| **Accuracy** | 85-90% | 98-99% |
| **Model Size** | 90MB | 3GB + 18MB |
| **Training Time** | 5-10 min | 2-3 hours |
| **Inference** | ~20ms | ~50ms |
| **Hardware** | CPU OK | GPU needed |
| **Best For** | Fast deployment | Maximum accuracy |

## 🔧 Setup for Supervisor (Testing the Code)

### 1. Clone Repository
```bash
git clone https://github.com/Dipto22299520/text-to-function.git
cd text-to-function
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare Data (Required)
Create `data/training_data.json`:
```json
{
  "function_1": ["query 1", "query 2", ...],
  "function_2": ["query 1", "query 2", ...]
}
```

### 4. Train & Test

**For SetFit**:
```bash
git checkout setfit
python setfit/train_setfit.py
python setfit/test_setfit.py
```

**For Qwen**:
```bash
git checkout qwen-classifier
python qwen-classifier/train_qwen_classifier.py
python qwen-classifier/test_qwen_classifier.py
python qwen-classifier/interactive_qwen.py
```

## 📝 Notes for Supervisor

### Why Separate Branches?
- **Clean organization**: Each approach isolated
- **Easy comparison**: Switch between implementations
- **Independent development**: Can be worked on separately
- **Clear documentation**: Each has its own README

### Data Not Included Because:
- Large file size (7,500+ samples)
- Privacy considerations
- Custom to your use case
- Easy to replace with supervisor's own data

### What Supervisor Needs to Test:
1. Python 3.8+ environment
2. CUDA-capable GPU (for Qwen)
3. Own labeled dataset (JSON format)
4. 30-60 minutes for testing

### Key Files to Review:
- `README.md` - Project overview
- `setfit/README.md` - SetFit documentation
- `qwen-classifier/README.md` - Qwen documentation
- `train_*.py` - Training implementations
- `interactive_qwen.py` - Demo of semantic understanding

## ✅ Verification Checklist

Before sharing with supervisor:

- [ ] All branches created (main, setfit, qwen-classifier)
- [ ] Code files uploaded to correct branches
- [ ] README files clear and complete
- [ ] .gitignore properly excludes data/models
- [ ] Requirements.txt includes all dependencies
- [ ] No sensitive data in commits
- [ ] Repository set to public (if applicable)
- [ ] GitHub Actions disabled (if not needed)

## 🤝 Contact

**Student**: Dipto  
**Email**: dipto.sumit@g.bracu.ac.bd  
**GitHub**: [@Dipto22299520](https://github.com/Dipto22299520)  
**Repository**: https://github.com/Dipto22299520/text-to-function

---

**Last Updated**: February 2026
