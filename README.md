# Lab 3.2: Plug-and-Play Pipelines

## Introduction

Welcome to Lab 3.2! In Lab 3.1, you manually created text representations (TF-IDF, Word2Vec, BERT embeddings). Now you'll use Hugging Face's `pipeline()` API to run complete end-to-end NLP tasks with a single line of code. You'll compare different pre-trained models on challenging examples and learn when generic models fail.

**The Big Idea:** Modern NLP is about choosing and using the right pre-trained model, not building from scratch.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Understand the three stages of NLP pipelines (tokenization → inference → post-processing)
- Use Hugging Face `pipeline()` API for sentiment analysis
- Compare multiple pre-trained models on the same task
- Apply a 5-criteria framework for model selection
- Identify when generic models fail (sarcasm, mixed sentiment, domain language)
- Benchmark models on accuracy and speed
- Make informed trade-off decisions for production use

---

## Getting Started

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Lab 3.1 (text representations)
- Understanding of transformers and embeddings
- Python 3.9+ installed
- 5GB free disk space (for model downloads)
- Stable internet connection (models download on first use)

### Setup Instructions

**Option 1: Local Setup**

1. Navigate to lab directory: `cd lab3_2_pipelines`
2. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter:
   ```bash
   jupyter notebook lab3_2_pipelines.ipynb
   ```

**Option 2: Google Colab**

1. Upload notebook to Google Drive
2. Open with Google Colab
3. Run setup cell (installs dependencies)
4. Models auto-download on first use

**Note:** First model download takes 2-5 minutes (~250MB-500MB)

---

## Lab Structure

### Exercise Overview

You'll build a benchmarking pipeline that compares two sentiment analysis models on **real IMDB movie reviews**. This isn't a toy dataset - you'll see actual production-grade performance and make informed trade-off decisions.

**Two Models to Compare:**
1. **Baseline:** DistilBERT (generic, fast, ~87-90% accurate)
2. **Challenger:** RoBERTa-base-SST-2 (larger, slower, ~89-92% accurate)

**Real Dataset:**
- IMDB movie reviews (same as Lab 3.1)
- 100 test samples (adjustable: 50-500)
- Ground truth labels for accuracy calculation
- Realistic performance metrics

---

## Key Concepts

### 1. NLP Pipeline Anatomy

Every modern NLP model has three stages:

**Stage 1: Tokenization (Preprocessing)**
- Converts text → integer IDs
- Example: "Hello world" → `[101, 7592, 2088, 102]`
- **Critical:** Must use tokenizer that matches model's training
- Handles: special tokens (`[CLS]`, `[SEP]`), padding, truncation

**Stage 2: Model Inference**
- Forward pass through neural network
- Input: Token IDs
- Output: Raw "logits" (unnormalized scores)
- Example: `[-2.3, 4.1]` (negative score, positive score)

**Stage 3: Post-Processing**
- Converts logits → human-readable output
- Applies softmax: `[-2.3, 4.1]` → `[0.01, 0.99]`
- Maps to labels: Index 1 → "POSITIVE"
- Returns: `{"label": "POSITIVE", "score": 0.99}`

### 2. Hugging Face Pipeline API

**The One-Line Solution:**
```python
from transformers import pipeline

# Create sentiment analyzer
classifier = pipeline("sentiment-analysis")

# Use it
result = classifier("I love this product!")
# → {"label": "POSITIVE", "score": 0.9998}
```

**What It Does:**
- ✅ Automatically loads tokenizer + model
- ✅ Handles all three pipeline stages
- ✅ Downloads and caches models
- ✅ Supports batch processing
- ✅ Works across 10+ NLP tasks

**Supported Tasks:**
- `sentiment-analysis` - Text classification
- `ner` - Named entity recognition
- `question-answering` - Extractive QA
- `summarization` - Text summarization
- `translation` - Language translation
- And many more...

### 3. Model Selection Framework

**5 Criteria for Choosing Models:**

**1. Task Compatibility**
- Does architecture match your goal?
- BERT-style for classification, GPT-style for generation
- Check model card "Intended uses"

**2. Domain Specificity**
- Was it trained on relevant data?
- General: `roberta-base` (Wikipedia, books)
- Social media: `twitter-roberta-base-sentiment`
- Financial: `finbert` (financial news)
- Medical: `Bio_ClinicalBERT` (clinical notes)

**3. Performance Metrics**
- How well on benchmarks?
- Check model card "Evaluation results"
- Key metrics: Accuracy, F1-score

**4. Size & Latency**
- Model sizes:
  - DistilBERT: ~66M params (~250MB) - Fast
  - BERT-base: ~110M params (~440MB) - Balanced
  - RoBERTa-large: ~355M params (~1.4GB) - Accurate
- Real-time mobile → DistilBERT
- Batch processing → RoBERTa-large

**5. Licensing**
- Can you use commercially?
- ✅ Apache 2.0, MIT - Commercial OK
- ⚠️ CC BY-NC - Non-commercial only
- Check model card "License" section

---

## What to Expect

### Expected Results (100 test samples)

| Model | Accuracy | Time (100 reviews) | Per Review | Model Size |
|-------|----------|-------------------|------------|------------|
| **DistilBERT** | ~87-90% | ~5-10s | ~0.05-0.10s | ~250MB |
| **RoBERTa** | ~89-92% | ~10-20s | ~0.10-0.20s | ~500MB |

**Why This Pattern?**
- DistilBERT: Fast baseline, good performance, production-ready
- RoBERTa: 1-3% better accuracy, 2-3x slower
- Both: Pre-trained on similar data (SST-2), so differences are modest
- Trade-off: Is 2% accuracy worth 2x speed cost?

**Key Insight:** Real-world model comparison shows incremental improvements and real trade-offs, not dramatic differences!

### Training Configuration

- **Dataset:** IMDB movie reviews (test set)
- **Sample size:** 100 reviews (adjustable: 50-500)
- **Task:** Binary sentiment classification (positive/negative)
- **Models:** DistilBERT (baseline) + RoBERTa-base-SST-2 (challenger)
- **Metrics:** Accuracy, inference time, disagreement analysis
- **Tools:** Hugging Face transformers, datasets library, pandas

---

## Common Issues and Troubleshooting

### Issue: First run very slow

**Cause:** Model downloading (~250MB-500MB)  
**Solution:** 
- Wait 2-5 minutes on first run
- Models cached in `~/.cache/huggingface/`
- Subsequent runs instant

### Issue: "Model not found" error

**Cause:** Typo in model name or offline  
**Solution:**
```python
# Check model exists on Hub first
# https://huggingface.co/models?pipeline_tag=text-classification

# Correct model name:
pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
```

### Issue: Different label formats

**Cause:** Some models use `LABEL_0`/`LABEL_1`, others `POSITIVE`/`NEGATIVE`  
**Solution:**
```python
# Normalize labels
def normalize_label(result):
    label_map = {"LABEL_0": "NEGATIVE", "LABEL_1": "POSITIVE", "LABEL_2": "NEUTRAL"}
    return label_map.get(result['label'], result['label'])
```

### Issue: Out of memory

**Cause:** Model too large for available RAM  
**Solution:**
- Use smaller model (DistilBERT instead of RoBERTa-large)
- Process one text at a time instead of batching
- Close other applications

### Issue: Slow inference on CPU

**Cause:** Expected behavior  
**Reality:**
- CPU inference: 0.5-2s per text
- GPU inference: 0.01-0.05s per text (10-100x faster)
**Solution:** Use smaller models or accept speed

---

## Lab Workflow

```
1. Setup
   - Import transformers, pandas
   - Create tricky test examples
   ↓
2. Baseline Model
   - Load default sentiment pipeline
   - Run on test data
   - Record predictions + time
   ↓
3. Challenger Model
   - Load Twitter RoBERTa
   - Run on same test data
   - Record predictions + time
   ↓
4. Comparison
   - Create pandas DataFrame
   - Compare predictions side-by-side
   - Analyze where models disagree
   ↓
5. Discussion
   - Why did baseline fail?
   - Did specialist model improve?
   - Speed vs accuracy trade-off?
   ↓
6. Experiments
   - Try your own tricky examples
   - Test domain-specific models
   - Explore other tasks (NER, QA)
```

---

## Key Insights to Discover

### 1. Real-World Performance Is Incremental

**Discovery:** RoBERTa only 1-3% better than DistilBERT  
**Why:** Both pre-trained on similar data (SST-2 sentiment dataset)  
**Lesson:** Production improvements are incremental, not dramatic

### 2. Speed Matters in Production

**Discovery:** RoBERTa 2-3x slower despite similar accuracy  
**Why:** Larger model (125M vs 66M parameters)  
**Lesson:** 2% accuracy gain might not justify 2x speed cost in real-time systems

### 3. Both Models Make Errors

**Discovery:** Neither model achieves 100%, both miss ~10-15% of reviews  
**Why:** Language is complex, sarcasm/mixed sentiment hard  
**Lesson:** No perfect model - always edge cases

### 4. Disagreements Reveal Edge Cases

**Discovery:** Models disagree on 10-20% of reviews  
**Why:** Different architectures, training approaches  
**Lesson:** Disagreements show where task is genuinely ambiguous

### 5. Production Decisions Require Context

**Discovery:** "Better" model depends on constraints  
**Why:** Speed, cost, accuracy requirements vary by use case  
**Lesson:** Always test on YOUR data with YOUR constraints

---

## Real-World Decision Framework

### Use DistilBERT When:
- ✅ Speed critical (real-time API, high throughput)
- ✅ 87-90% accuracy acceptable
- ✅ CPU-only infrastructure
- ✅ Budget limited (cheaper inference)
- ✅ Good-enough baseline needed quickly

### Use RoBERTa When:
- ✅ Accuracy paramount (customer-facing, high-stakes)
- ✅ GPU available (mitigates speed penalty)
- ✅ Batch processing (not real-time)
- ✅ 2-3% accuracy gain justifies cost
- ✅ Quality over speed priority

### Reality Check:
- Most companies **start with DistilBERT** (fast, good enough)
- **Upgrade to RoBERTa** if accuracy becomes critical
- **A/B test in production** to measure real impact
- Consider **hybrid approaches**: DistilBERT for filtering, RoBERTa for final classification

---

## Experiments to Try

### 1. Vary Sample Size
- Try 50 samples (quick: ~2 min)
- Try 100 samples (balanced: ~5 min)
- Try 500 samples (comprehensive: ~20 min)
- Plot: accuracy vs sample size

### 2. Test Other Models
- BERT-base: `nlptown/bert-base-multilingual-uncased-sentiment`
- Larger RoBERTa: `roberta-large` (much slower, slightly better)
- Compare 3-4 models on same data

### 3. Different Datasets
- Your own product reviews
- Twitter data (if available)
- Amazon reviews
- See how model performance varies

### 4. Error Analysis
- Find all disagreements between models
- Analyze which types of reviews both miss
- Can you identify patterns?

### 5. Speed Optimization
- Batch processing: Compare batch sizes (16, 32, 64)
- GPU vs CPU (if GPU available)
- Measure throughput (reviews per second)

---

## Tips for Success

- **Be patient:** First model download takes 2-5 minutes
- **Expect failures:** Models getting examples wrong is the point!
- **Compare systematically:** Same data, same metrics, fair comparison
- **Read model cards:** Essential info on training, performance, licensing
- **Test on YOUR data:** Benchmarks don't predict real-world performance
- **Embrace trade-offs:** No perfect model, always constraints
- **Experiment freely:** Try different models, tasks, examples

---

## Connection to Other Labs

| Lab | Focus | Key Learning |
|-----|-------|--------------|
| **Lab 3.1** | Text representations | Manual vectorization (TF-IDF, BERT embeddings) |
| **Lab 3.2** | Pipeline API | **Automated end-to-end models, model comparison** |
| Lab 3.3 | Summarization | Building specific application |
| Lab 3.4 | Architectures | RNN vs Transformer comparison |

**Progression:** Representations (3.1) → Tools (3.2) → Application (3.3) → Deep Dive (3.4)

---

## Additional Resources

### Essential:
- [Hugging Face Model Hub](https://huggingface.co/models)
- [Pipeline Documentation](https://huggingface.co/docs/transformers/main_classes/pipelines)
- [Model Cards Guide](https://huggingface.co/docs/hub/model-cards)

### Deep Dives:
- [How to Choose a Model](https://huggingface.co/docs/transformers/model_doc/auto)
- [Production Best Practices](https://huggingface.co/docs/transformers/performance)
- [Hugging Face Course](https://huggingface.co/course/chapter1/1)

### Videos:
- [Pipeline API Tutorial](https://www.youtube.com/watch?v=tiZFewofSLM)
- [Model Selection Strategy](https://www.youtube.com/watch?v=wC0PpWjNn4k)

---

Good luck exploring the power of pre-trained models! Remember: choosing the right model is often more important than building a custom one. 🚀
