# **Module Name: NLP Pipelines - From Theory to Practice**

**Module Time:** 120 minutes

---

**What This Module is About:**  
This module demystifies modern NLP pipelines, showing students how to leverage pre-trained models through Hugging Face's pipeline API. Students learn the three-stage architecture (tokenization → inference → post-processing), compare multiple models on challenging examples, and develop a framework for selecting the right model for production use.

**Core Objectives:**  
- Understand the three stages of NLP pipelines (tokenization, inference, post-processing)
- Use Hugging Face `pipeline()` API for rapid prototyping
- Apply model selection framework based on task, domain, size, and license
- Build comparative benchmarks evaluating accuracy and speed
- Recognize when generic models fail (sarcasm, domain-specific language, mixed sentiment)

**Must-Hit Topics:**  
- Pipeline anatomy: tokenization (vocab matching, special tokens), model inference (forward pass), post-processing (logits → labels)
- Hugging Face pipeline abstraction: one-line sentiment analysis, NER, summarization
- Model selection criteria: task compatibility, domain specificity, size/latency, licensing
- Practical benchmarking: comparing DistilBERT vs RoBERTa on tricky examples
- Production considerations: batching, overhead, when NOT to use pipeline API

---

## 1. **The Anatomy of an NLP Pipeline (Under the Hood)**
**(Time: ~20 minutes)**

-   **Purpose:** Demystify what happens between raw text input and model prediction. Students often think of models as "magic boxes" - this section breaks down the mechanics.

-   **Talking Points:**
    
    -   **The NLP Workflow Evolution:**
        -   **Lab 3.1 approach:** Manual vectorization (TF-IDF/embeddings) → classifier
        -   **Modern approach:** End-to-end neural pipelines (Transformers)
        -   **Why the change?** Transformers learn representations during training, need specific preprocessing
    
    -   **The Three Essential Stages:**
        
        **Stage 1: Preprocessing (Tokenization)**
        -   **What it does:** Converts raw strings → integer IDs that model understands
        -   **Critical details:**
            -   Must use EXACT tokenizer model was trained with
            -   "Hello world" might become `[101, 7592, 2088, 102]` (BERT vocab)
            -   Different models = different vocabularies = different IDs
        -   **Special tokens:**
            -   `[CLS]`: Classification token (start of sequence)
            -   `[SEP]`: Separator token (end of sequence or between sentences)
            -   `[PAD]`: Padding (to make all sequences same length in batch)
        -   **Handling length:**
            -   Truncation: Cut text if > 512 tokens (BERT's max)
            -   Padding: Add `[PAD]` tokens if < 512
        
        **Stage 2: Model Inference**
        -   **What it does:** Forward pass through neural network (Transformer)
        -   **Input:** Token IDs `[101, 7592, 2088, 102]`
        -   **Output:** Raw "logits" (unnormalized scores)
        -   **Example:** `[-2.3, 4.1]` (negative score, positive score)
        -   **Not human-readable yet!** Need post-processing
        
        **Stage 3: Post-Processing**
        -   **What it does:** Converts logits → human-readable output
        -   **Steps:**
            1. Apply softmax: `[-2.3, 4.1]` → `[0.01, 0.99]` (probabilities)
            2. Map to labels: Index 1 → "POSITIVE"
            3. Return: `{"label": "POSITIVE", "score": 0.99}`
        -   **Task-specific:** NER maps to token-level labels, QA extracts span, etc.
    
    -   **Why This Matters:**
        -   **Debugging:** When model fails, which stage is wrong? (Wrong tokenizer? Bad inference? Poor post-processing?)
        -   **Optimization:** In production, you can batch tokenization, use GPU for inference, cache results
        -   **Understanding:** "Why does my model fail on this text?" Often tokenization issue (unknown words, length)

-   **Teaching Tips:**
    -   **Show tokenization example:** Use `tokenizer.encode("Hello world")` to show actual IDs
    -   **Visualize pipeline:** Draw three boxes on board: Text → Tokens → Logits → Label
    -   **Common misconception:** "I can use any tokenizer with any model" → NO! Must match training
    -   **Analogy:** "Like cooking recipe: you must use ingredients chef trained with. Can't swap salt for sugar."
    -   **Preview Lab:** "Lab will compare models - understanding pipeline helps debug differences"

---

## 2. **The Hugging Face `pipeline` Abstraction**
**(Time: ~20 minutes)**

-   **Purpose:** Introduce the high-level API that automates all three stages, enabling rapid prototyping.

-   **Talking Points:**
    
    -   **The "Easy Button" for NLP:**
        -   Hugging Face `pipeline()` handles tokenization + inference + post-processing
        -   One function call: `classifier("I love this!")` → `{"label": "POSITIVE", "score": 0.99}`
        -   **Massive productivity boost:** No need to manually handle tokenizers, models, devices
    
    -   **Supported Tasks (with examples):**
        
        **1. Sentiment Analysis (Text Classification)**
        ```python
        from transformers import pipeline
        classifier = pipeline("sentiment-analysis")
        result = classifier("I love this product!")
        # {"label": "POSITIVE", "score": 0.9998}
        ```
        
        **2. Named Entity Recognition (NER)**
        ```python
        ner = pipeline("ner")
        result = ner("Apple CEO Tim Cook announced the new iPhone in Cupertino.")
        # [{"entity": "ORG", "word": "Apple"}, {"entity": "PER", "word": "Tim Cook"}, ...]
        ```
        
        **3. Question Answering (Extractive)**
        ```python
        qa = pipeline("question-answering")
        result = qa(question="Who is the CEO?", context="Apple CEO is Tim Cook.")
        # {"answer": "Tim Cook", "score": 0.98}
        ```
        
        **4. Summarization**
        ```python
        summarizer = pipeline("summarization")
        result = summarizer("Long article text here...", max_length=50)
        # {"summary_text": "Brief summary..."}
        ```
        
        **5. Translation**
        ```python
        translator = pipeline("translation_en_to_fr")
        result = translator("Hello, how are you?")
        # {"translation_text": "Bonjour, comment allez-vous?"}
        ```
    
    -   **What Happens Under the Hood:**
        ```python
        # When you call pipeline("sentiment-analysis"):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        # Pipeline automatically does this:
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
        model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
        
        # Then for each text:
        # 1. Tokenize
        inputs = tokenizer("I love this!", return_tensors="pt")
        # 2. Infer
        outputs = model(**inputs)
        # 3. Post-process
        probs = softmax(outputs.logits)
        label = id_to_label[probs.argmax()]
        ```
    
    -   **Specifying Custom Models:**
        ```python
        # Default (generic DistilBERT)
        classifier = pipeline("sentiment-analysis")
        
        # Specific model (Twitter-tuned RoBERTa)
        classifier = pipeline("sentiment-analysis", 
                             model="cardiffnlp/twitter-roberta-base-sentiment-latest")
        
        # Domain-specific (Financial)
        classifier = pipeline("sentiment-analysis",
                             model="ProsusAI/finbert")
        ```
    
    -   **Batch Processing:**
        ```python
        # Process multiple texts at once (faster)
        texts = ["I love this!", "This is terrible.", "It's okay."]
        results = classifier(texts)
        # Returns list of predictions
        ```

-   **Teaching Tips:**
    -   **Live demo:** Run sentiment analysis on student-provided sentences
    -   **Show task variety:** Demo 2-3 different tasks (sentiment, NER, QA) to show versatility
    -   **Emphasize ease:** "5 lines of code to production-grade sentiment analysis"
    -   **Preview limitations:** "But what if default model doesn't work? That's where model selection comes in"
    -   **Common pitfall:** First run downloads model (~250MB) - takes 1-2 minutes, cached after

---

## 3. **Framework for Selecting Pre-Trained Models**
**(Time: ~20 minutes)**

-   **Purpose:** Provide structured decision-making framework for choosing among 500,000+ models on Hugging Face Hub.

-   **Talking Points:**
    
    -   **The Model Selection Problem:**
        -   Hugging Face Hub: 500,000+ models (and growing)
        -   "Which model should I use?" is THE critical question
        -   Wrong choice = poor accuracy, slow inference, or licensing issues
    
    -   **The 5-Criteria Framework:**
        
        **Criterion 1: Task Compatibility**
        -   **Question:** Does model architecture match your task?
        -   **Examples:**
            -   ✅ BERT-style encoder for classification (sentiment, NER)
            -   ✅ GPT-style decoder for generation (text completion)
            -   ✅ T5-style encoder-decoder for seq2seq (translation, summarization)
            -   ❌ Don't use GPT for classification (much slower than BERT for same task)
        -   **How to check:** Model card "Intended uses" section
        
        **Criterion 2: Domain Specificity**
        -   **Question:** Was model trained on relevant data?
        -   **Examples:**
            -   General: `roberta-base` (web text, books, Wikipedia)
            -   Social media: `twitter-roberta-base-sentiment` (tweets)
            -   Financial: `finbert` (financial news, reports)
            -   Medical: `Bio_ClinicalBERT` (clinical notes)
            -   Legal: `legal-bert-base-uncased` (legal documents)
        -   **Impact:** Domain-specific models can be 5-10% more accurate
        -   **Trade-off:** More specialized = better in domain, worse out-of-domain
        
        **Criterion 3: Performance Metrics**
        -   **Question:** How well does it perform on benchmarks?
        -   **Where to look:** Model card "Evaluation results" section
        -   **Key metrics:**
            -   Classification: Accuracy, F1-score
            -   NER: Entity F1
            -   QA: Exact Match, F1
            -   Language modeling: Perplexity
        -   **Benchmarks to know:**
            -   GLUE: General Language Understanding (classification tasks)
            -   SQuAD: Question Answering
            -   CoNLL: Named Entity Recognition
        -   **Caution:** Benchmark performance ≠ real-world performance
        
        **Criterion 4: Size & Latency Constraints**
        -   **Question:** What are your computational limits?
        -   **Model sizes:**
            -   Tiny: DistilBERT (~66M params, ~250MB)
            -   Base: BERT-base (~110M params, ~440MB)
            -   Large: BERT-large (~340M params, ~1.3GB)
            -   XL: RoBERTa-large (~355M params, ~1.4GB)
        -   **Inference speed (relative):**
            -   DistilBERT: 1x (baseline)
            -   BERT-base: 1.5x slower
            -   BERT-large: 3x slower
            -   RoBERTa-large: 3.5x slower
        -   **Use cases:**
            -   Real-time mobile app → DistilBERT or smaller
            -   CPU-only server → BERT-base or DistilBERT
            -   GPU batch processing → RoBERTa-large (maximize accuracy)
            -   Edge devices → Quantized models (8-bit, 4-bit)
        
        **Criterion 5: Licensing**
        -   **Question:** Can you use this commercially?
        -   **Common licenses:**
            -   ✅ **Apache 2.0**: Commercial use, modification, distribution (most permissive)
            -   ✅ **MIT**: Similar to Apache 2.0
            -   ⚠️ **CC BY-NC 4.0**: Non-commercial only (research/education)
            -   ⚠️ **Llama Community License**: Restricted commercial use
            -   ❌ **Research-only**: Cannot use in production
        -   **How to check:** Model card "License" section
        -   **Critical for startups:** Apache 2.0 or MIT only
    
    -   **Decision Tree Example:**
        ```
        Task: Sentiment analysis on customer reviews
        ↓
        Domain: General e-commerce (not specialized)
        ↓
        Constraints: Real-time API on CPU
        ↓
        License: Must be commercial
        ↓
        CHOICE: distilbert-base-uncased-finetuned-sst-2-english
        WHY: Fast, accurate enough (~90%), Apache 2.0, proven on SST-2
        ```

-   **Teaching Tips:**
    -   **Show Hugging Face Hub:** Navigate live, filter by task, sort by downloads
    -   **Read model cards together:** Pick 2-3 models, compare cards side-by-side
    -   **Discuss trade-offs:** "If you had unlimited GPUs, which would you choose? What about on a phone?"
    -   **Real-world example:** "Client wants sentiment analysis in production. Walk me through selection."
    -   **Common mistake:** "Biggest model = best" → No! Context matters

---

## 4. **Lab: Plug-and-Play Benchmarking**
**(Time: ~45 minutes, 10 min intro + 35 min hands-on)**

-   **Purpose:** Students build reusable benchmarking pipeline, comparing models on challenging examples where generic models typically fail.

-   **Lab Overview:**
    -   **Dataset:** IMDB movie reviews (100 samples from test set, adjustable 50-500)
    -   **Models:** Baseline (DistilBERT), Challenger (RoBERTa-base-SST-2)
    -   **Metrics:** Accuracy, inference time, error analysis, disagreements between models
    -   **Outcome:** Students see real-world performance differences and make production trade-off decisions

-   **Step-by-Step Walkthrough:**
    
    **Step 1: Load IMDB Dataset (5 minutes)**
    ```python
    from datasets import load_dataset
    
    # Load IMDB test set
    dataset = load_dataset('imdb')
    test_df = pd.DataFrame(dataset['test'])
    
    # Sample 100 reviews for comparison
    SAMPLE_SIZE = 100  # Adjustable: 50 (quick), 100 (good), 500 (comprehensive)
    test_sample = test_df.sample(n=SAMPLE_SIZE, random_state=42)
    texts = test_sample['text'].tolist()
    labels = test_sample['label'].tolist()  # 0=negative, 1=positive
    ```
    -   Show students: Real movie reviews, balanced dataset
    -   Adjustable size: 50 samples (~2 min), 100 samples (~5 min), 500 samples (~20 min)
    -   Same dataset as Lab 3.1 for consistency
    -   Real ground truth labels for accuracy calculation
    
    **Step 2: Baseline Model (5 minutes)**
    ```python
    from transformers import pipeline
    import time
    
    # Default pipeline (DistilBERT)
    baseline = pipeline("sentiment-analysis")
    
    # Run on all 100 reviews
    start = time.time()
    baseline_results = baseline(texts, truncation=True, max_length=512)
    baseline_time = time.time() - start
    
    # Calculate accuracy
    baseline_preds = [1 if r['label'] == 'POSITIVE' else 0 for r in baseline_results]
    baseline_acc = sum([p == l for p, l in zip(baseline_preds, labels)]) / len(labels)
    ```
    -   **Expected behavior:**
        -   Accuracy: ~87-90% on IMDB (good performance)
        -   Time: ~5-10 seconds for 100 reviews on CPU
        -   Fast baseline suitable for production
    
    **Step 3: RoBERTa Challenger (7 minutes)**
    ```python
    # Load RoBERTa fine-tuned on SST-2
    roberta_model = pipeline(
        "sentiment-analysis",
        model="textattack/roberta-base-SST-2"
    )
    
    # Run on same data
    start = time.time()
    roberta_results = roberta_model(texts, truncation=True, max_length=512)
    roberta_time = time.time() - start
    
    # Calculate accuracy
    roberta_preds = [1 if r['label'] == 'POSITIVE' else 0 for r in roberta_results]
    roberta_acc = sum([p == l for p, l in zip(roberta_preds, labels)]) / len(labels)
    ```
    -   **Expected results:**
        -   Accuracy: ~89-92% (1-3% better than DistilBERT)
        -   Time: ~10-20 seconds for 100 reviews (2-3x slower)
        -   Better on complex/nuanced reviews
        -   Trade-off: slight accuracy gain, significant speed cost
    
    **Step 4: Optional Domain Model (5 minutes)**
    ```python
    # If relevant to students: other specialized models
    # Financial sentiment
    # finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    
    # Multilingual
    # multilingual = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")
    ```
    -   **Only if time allows or student interest**
    -   **Point:** Domain models excel in-domain, may underperform on general text
    
    **Step 5: Comparison and Error Analysis (8 minutes)**
    ```python
    import pandas as pd
    
    # Create comparison table
    comparison = pd.DataFrame({
        'Model': ['DistilBERT', 'RoBERTa'],
        'Accuracy (%)': [baseline_acc*100, roberta_acc*100],
        'Time (s)': [baseline_time, roberta_time],
        'Per Review (s)': [baseline_time/len(texts), roberta_time/len(texts)]
    })
    
    print(f"\nAccuracy improvement: {(roberta_acc - baseline_acc)*100:.2f} percentage points")
    print(f"Speed cost: RoBERTa is {(roberta_time/baseline_time - 1)*100:.1f}% slower")
    print(comparison)
    
    # Find disagreements
    disagreements = [i for i, (b, r) in enumerate(zip(baseline_preds, roberta_preds)) if b != r]
    print(f"\nModels disagree on {len(disagreements)} reviews ({len(disagreements)/len(texts)*100:.1f}%)")
    
    # Show examples where RoBERTa fixed DistilBERT errors
    fixes = [i for i in disagreements if baseline_preds[i] != labels[i] and roberta_preds[i] == labels[i]]
    print(f"RoBERTa fixed {len(fixes)} errors that DistilBERT made")
    ```
    -   **What to look for:**
        -   Typical: 1-3% accuracy improvement
        -   Speed: 2-3x slower (10-20s vs 5-10s for 100 reviews)
        -   Disagreements: Usually 10-20% of reviews
        -   Neither model perfect: both make errors
    
    **Step 6: Analysis Discussion (10 minutes)**
    -   **Is 2% accuracy worth 2x speed?**
        -   Depends on use case!
        -   Real-time API: Probably use DistilBERT
        -   Batch processing: Consider RoBERTa
        -   Customer-facing: Accuracy might justify cost
    -   **What types of reviews do both models miss?**
        -   Complex mixed sentiment
        -   Heavy sarcasm (both struggle)
        -   Very long reviews (truncation issues)
        -   Domain-specific jargon
    -   **Production decision:**
        -   Most start with DistilBERT (fast, good enough)
        -   Upgrade to RoBERTa if accuracy becomes critical
        -   A/B test in production to measure real impact

-   **Common Issues:**
    -   **"First run taking forever?"** → Model downloading (250MB-1GB), wait 2-5 min, cached after
    -   **"Accuracy seems low?"** → 87-92% is actually good for sentiment analysis
    -   **"Why only 2% difference?"** → Both models pre-trained on similar data (SST-2), small gains expected
    -   **"Out of memory?"** → Reduce SAMPLE_SIZE from 100 to 50
    -   **"Different label format?"** → Both use POSITIVE/NEGATIVE, should match

-   **Teaching Tips:**
    -   **Set realistic expectations:** "87-92% is professional-grade performance"
    -   **Emphasize trade-offs:** "2% accuracy costs 2x speed - worth it?"
    -   **Connect to Lab 3.1:** "Lab 3.1 = build representations. Lab 3.2 = use pre-built models"
    -   **Celebrate disagreements:** "Models disagree = we found edge cases to study"
    -   **Real-world connection:** "Most companies start with DistilBERT, upgrade if needed"
    -   **Extension:** "Try your own reviews - product reviews, tweets, etc."

---

## 5. **Wrap-Up and Reflection**
**(Time: ~15 minutes)**

-   **Purpose:** Consolidate learning, discuss production considerations, preview next labs.

-   **Key Takeaways:**
    
    -   **Pipeline Anatomy:**
        -   Three stages: tokenization → inference → post-processing
        -   Each stage critical for debugging and optimization
        -   Must use matching tokenizer for each model
    
    -   **Hugging Face Power:**
        -   `pipeline()` API = 5 lines to production-grade NLP
        -   Supports 10+ tasks out of the box
        -   Easy to swap models for comparison
    
    -   **Model Selection:**
        -   5 criteria: task, domain, performance, size, license
        -   No universal "best" model
        -   Trade-offs everywhere: accuracy vs speed vs cost
    
    -   **Benchmarking Insights:**
        -   Generic models fail on sarcasm, slang, domain jargon
        -   Specialized models excel in-domain, risk out-of-domain
        -   Always test on YOUR actual data, not just benchmarks

-   **Reflection Questions:**
    
    1. **"Why might we NOT want to use `pipeline()` API in production processing 10M tweets/day?"**
        -   Answer: Overhead from abstraction
        -   `pipeline()` adds convenience wrappers (type checking, device handling)
        -   For scale: use raw tokenizer + model, batch efficiently
        -   Savings: 10-20% faster, lower memory
        -   But: lose convenience, must handle edge cases yourself
    
    2. **"If analyzing medical records for patient sentiment, why would standard BERT fail?"**
        -   Answer: Vocabulary mismatch
        -   Medical jargon: "myocardial infarction", "dyspnea", "tachycardia"
        -   Standard BERT: Trained on Wikipedia, books (general text)
        -   Solution: Use `Bio_ClinicalBERT` or `PubMedBERT`
        -   Domain-specific models: 10-15% better in medical domain
    
    3. **"What happened with mixed review ('acting superb, script trash')?"**
        -   Answer: Standard sentiment models pick one aspect
        -   They output single label: POSITIVE or NEGATIVE
        -   Mixed sentiment requires aspect-based analysis
        -   Solution: Use aspect-based sentiment models or NER + sentiment
        -   Or: Split into sentences, analyze separately

-   **Production Considerations:**
    
    -   **When to use `pipeline()` API:**
        -   ✅ Prototyping and proof-of-concept
        -   ✅ Low-volume production (<1000 requests/day)
        -   ✅ Internal tools where convenience > optimization
    
    -   **When to use raw tokenizer + model:**
        -   ✅ High-volume production (>10K requests/day)
        -   ✅ Custom batching logic
        -   ✅ Need to optimize memory/latency
        -   ✅ Custom post-processing requirements
    
    -   **Optimization strategies:**
        -   Batch processing (10-100x faster than one-by-one)
        -   Model quantization (8-bit, 4-bit for speed)
        -   ONNX runtime (2-3x faster inference)
        -   Caching (for repeated queries)
        -   GPU acceleration (10-50x faster than CPU)

-   **Next Steps:** 
    -   Lab 3.3 will build a text summarizer from scratch
    -   Lab 3.4 will compare different model architectures (RNN vs Transformer)
    -   Unit 3 progression: Representations (3.1) → Tools (3.2) → Application (3.3) → Architecture (3.4)

---

## **Additional Instructor Notes**

### Pre-Lab Checklist:

Students should:
- [ ] Have completed Lab 3.1 (text representations)
- [ ] Install: `transformers`, `torch`, `pandas`, `datasets`
- [ ] Stable internet for model downloads (~750MB total)
- [ ] 5GB free disk space (for model caching + IMDB dataset)
- [ ] Patience for first model download (2-5 minutes each)

### Important Reminders:

- **Real dataset context:** 87-92% accuracy is professional-grade, not "only"
- **Model downloads:** First run downloads ~750MB total (DistilBERT + RoBERTa)
- **Realistic expectations:** 1-3% accuracy improvement is typical and meaningful
- **Trade-offs are key:** Speed vs accuracy decisions mirror production reality
- **Connect to Lab 3.1:** Same IMDB data, different approach (representations vs pipelines)

### Demo Ideas:

1. **Live sentiment test:** Have class provide sentences, run through models
2. **Model card tour:** Show how to read and interpret model cards
3. **Failure showcase:** Collect worst predictions, discuss why they failed
4. **Speed comparison:** Time same text on CPU vs GPU if available

### Extension Topics:

- Custom fine-tuning (covered in Unit 4)
- Multilingual models (mBERT, XLM-R)
- Zero-shot classification (no training data needed)
- Few-shot learning with prompts

### Troubleshooting:

| Problem | Solution |
|---------|----------|
| Model download fails | Check internet, try different mirror, use local model |
| Out of memory | Reduce batch size, use smaller model (DistilBERT) |
| Wrong label format | Normalize: map LABEL_0→NEGATIVE, LABEL_1→POSITIVE |
| Slow on CPU | Expected! Mention GPU would be 10-50x faster |
| "ModuleNotFoundError" | Run `pip install transformers torch` |

---

## **Session Resources**

### Essential:
- [Hugging Face Hub](https://huggingface.co/models) - Model repository
- [Transformers Pipeline Docs](https://huggingface.co/docs/transformers/main_classes/pipelines)
- [Model Cards Guide](https://huggingface.co/docs/hub/model-cards)

### Deep Dives:
- [How Transformers Work (Illustrated)](http://jalammar.github.io/illustrated-transformer/)
- [Papers with Code - NLP SOTA](https://paperswithcode.com/area/natural-language-processing)
- [Hugging Face Course](https://huggingface.co/course/chapter1/1)

### Videos:
- [HuggingFace Pipeline Tutorial](https://www.youtube.com/watch?v=tiZFewofSLM)
- [Choosing the Right Model](https://www.youtube.com/watch?v=wC0PpWjNn4k)

This comprehensive session bridges understanding of NLP pipeline mechanics with practical model selection and benchmarking skills, preparing students for production-ready NLP development.
