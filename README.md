# SDG Indicator Text Classification

An applied machine learning system designed to automatically classify text documents (tenders, project grants, reports, organizations, and news) according to the relevant indicators of **Sustainable Development Goal 3 (SDG 3): Good Health and Well-being**. 

This system classifies documents into 27 unique SDG 3 target indicators, handling the multi-label nature of text corpus where documents can address several health targets simultaneously.

---

## Project Structure

```bash
├── Dataset/
│   ├── Devex_train.csv             # Training data (contains text and Label 1 to 12)
│   ├── Devex_test_questions.csv    # Test data (contains text; target labels omitted)
│   └── Devex_test_predictions.csv  # Final generated predictions on the test set
├── notebooks/
│   └── SDG_Classification_Colab.ipynb # End-to-end Jupyter notebook optimized for Google Colab
├── src/
│   ├── preprocessing.py            # Clean text (HTML tag removal, lowercase, lemmatization/stemming)
│   ├── features.py                 # Feature extractor (TF-IDF & pre-trained S-BERT embeddings)
│   ├── models.py                   # Multi-label wrappers (Binary Relevance, Classifier Chains, custom Label Powerset)
│   ├── train.py                    # Experiment tracking, model evaluation & serialization
│   └── predict.py                  # Predicts target indicators on test set matching expected format
├── results/
│   ├── experiment_results.csv      # Logged metrics for all 10 experiments
│   ├── model_comparison.png        # Comparison chart of Hamming Loss
│   └── label_distribution.png      # Class distribution chart of SDG 3 indicators
├── models/                         # Serialized best-performing pipeline components (pickle format)
├── requirements.txt                # List of system dependency requirements
├── generate_report.py              # Compiles final PDF academic report
└── Group_Alpha_Assignment2.pdf     # The final compiled professional PDF academic report
```

---

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/group-alpha/sdg-text-classification.git
   cd sdg-text-classification
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK corpora**:
   ```bash
   python3 -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab')"
   ```

---

## Execution Guide

### 1. Model Training & Experiments
Run the training script to execute all 10 experiments, print results, serialize the best-performing model, and save comparison charts:
```bash
python3 src/train.py
```

### 2. Generate Test Predictions
Run the inference script to make predictions on the test set and format them into `Dataset/Devex_test_predictions.csv`:
```bash
python3 src/predict.py
```

### 3. Compile PDF Academic Report
Run the report generation script to build the academic paper PDF document:
```bash
python3 generate_report.py
```

---

## Experimental Results

The classification system was evaluated on a standard 80/20 train/validation split. The primary rubric evaluation metric is **Hamming Loss** (lower is better):

| Exp | Experiment Name | Model Description | Hamming Loss | F1 Micro | F1 Macro | Precision Micro | Recall Micro |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **E1** | Baseline | TF-IDF (1-1 words, 5k) + BR + LogReg | 0.05379 | 0.45006 | 0.27359 | 0.86199 | 0.30453 |
| **E2** | Stemming | TF-IDF (Stemmed, 5k) + BR + LogReg | 0.05336 | 0.45414 | 0.27701 | 0.87136 | 0.30710 |
| **E3** | N-grams | TF-IDF (1-2 word ngrams, 10k) + BR + LogReg | 0.05441 | 0.43806 | 0.26108 | 0.86398 | 0.29341 |
| **E4** | **LinearSVC (Best)** | **TF-IDF (1-1 words, 5k) + BR + LinearSVC** | **0.04662** | **0.60148** | **0.52862** | **0.78700** | **0.48674** |
| **E5** | Random Forest | TF-IDF (1-1 words, 5k) + BR + RandomForest | 0.05101 | 0.50980 | 0.37763 | 0.83463 | 0.36698 |
| **E6** | Classifier Chains | TF-IDF (1-1 words, 5k) + CC + LogReg | 0.05336 | 0.48292 | 0.27484 | 0.80600 | 0.34474 |
| **E7** | Label Powerset | TF-IDF (1-1 words, 5k) + LP + LogReg | 0.05911 | 0.47530 | 0.27285 | 0.66309 | 0.37040 |
| **E8** | S-BERT | Sentence Embeddings (all-MiniLM-L6-v2) + BR + LogReg | 0.05639 | 0.42857 | 0.25613 | 0.80094 | 0.29256 |
| **E9** | Tuned LinearSVC | TF-IDF (1-1 words, 5k) + BR + LinearSVC (C=2.0) | 0.04674 | 0.61741 | 0.55483 | 0.75589 | 0.52181 |
| **E10** | MLP Network | TF-IDF (1-1 words, 5k) + BR + MLP | 0.05318 | 0.48931 | 0.29280 | 0.80000 | 0.35244 |

### Key Discussion Points:
1. **Model Performance**: `LinearSVC` (E4) achieved the lowest Hamming Loss (0.04662) due to SVMs' strong generalization on high-dimensional sparse representations (like TF-IDF matrices).
2. **Label Correlation**: While `Classifier Chains` (E6) modeled label correlations, error propagation across sequential labels limited its overall Hamming Loss improvement compared to independent `Binary Relevance`.
3. **Label Powerset**: Treating label combinations as distinct classes (E7) led to high sparsity (classes with a single instance), reducing overall performance.
