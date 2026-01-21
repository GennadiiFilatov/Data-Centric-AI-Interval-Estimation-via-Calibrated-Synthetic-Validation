# Data-Centric-AI-Interval-Estimation-via-Calibrated-Synthetic-Validation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Research](https://img.shields.io/badge/Research-Master's%20Thesis-orange)](https://github.com/GennadiiFilatov/Data-Centric-AI-Interval-Estimation-via-Calibrated-Synthetic-Validation)

---

## Overview

This repository contains the implementation and experimental framework for my master's research work on **calibrated synthetic data validation for machine learning model selection**. The core problem we tackle: **how can we reliably select ML models when we have limited labeled validation data?**

### The Problem

In tabular data domains (healthcare, finance, science), getting labeled validation data is expensive and time-consuming. Synthetic data could be a solution, but current approaches lack theoretical guarantees and often produce misleading model rankings. This leads to:
- Poor model selection decisions
- Wasted computational resources
- Unreliable performance estimates

### Our Solution

We develop a framework based on **ridge regression calibration for tabular data with interpretability** that:
1. Generates synthetic validation data using multiple generators (CTGAN, TVAE, TabPFN, Gaussian Copula)
2. Calibrates synthetic data by learning per-sample weights that align synthetic errors with real validation errors
3. Provides theoretical guarantees on rank preservation through total variation analysis
4. Delivers confidence intervals for model performance estimates

**Key Results:**
- Rank preservation: **6.7% → 72.7%** after calibration (Mushroom dataset, CTGAN)
- Spearman correlation: **≥0.75** between synthetic and real model rankings across most setups
- Works across **44 model architectures** (ensemble, linear, SVM, neural networks, etc.)
- Validated on **5 UCI datasets** (Mushroom, Obesity, German Credit, Heart Disease, Diabetes)

---

## Repository Structure

```
├── Synthetic_Data_for_Validation.ipynb  # Main experimental notebook
├── README.md                             # This file
└── ganmodels/                           # Cached trained GAN models (gitignored)
```

### Key Components in Notebook

1. **Theoretical Framework** (`TheoreticalFramework` class)
   - Disagreement region computation
   - Risk difference calculation
   - Total variation estimation
   - Rank preservation checks

2. **Data Loading** (`DataLoader` class)
   - UCI dataset loaders (Adult, Diabetes, Mushroom, etc.)
   - Preprocessing pipeline
   - Train/test splitting with stratification

3. **Synthetic Generators** (`SyntheticDataGenerator` class)
   - CTGAN, TVAE, Gaussian Copula (via SDV library)
   - TabPFN (pre-trained foundation model)
   - TabDDPM (diffusion-based, via synthcity - optional)
   - Optuna-based hyperparameter tuning
   - Quality metrics (SWD, KS, correlation MAE)

4. **Calibration** (`SyntheticDataCalibrator` class)
   - Ridge regression per class
   - Sample weight computation
   - Calibrated error estimation

5. **Evaluation** (`EvaluationMetrics`, `ConfidenceIntervalEstimator`)
   - Spearman rank correlation
   - Bootstrap confidence intervals
   - Rank preservation rate
   - Total variation diagnostics

6. **Experiment Runner** (`ExperimentRunner` class)
   - End-to-end pipeline orchestration
   - GAN caching and loading
   - SHAP-based weight analysis
   - Comprehensive visualization

7. **SHAP Analysis** (`ShapWeightAnalyzer` class)
   - Feature importance for calibration weights
   - Dependence plots
   - Waterfall explanations

---

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU recommended for CTGAN/TVAE training (but not required)

### Installation

```bash
# Clone the repository
git clone https://github.com/GennadiiFilatov/Data-Centric-AI-Interval-Estimation-via-Calibrated-Synthetic-Validation.git
cd Data-Centric-AI-Interval-Estimation-via-Calibrated-Synthetic-Validation

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install numpy pandas torch scikit-learn scipy matplotlib seaborn
pip install sdv  # Synthetic Data Vault (CTGAN, TVAE)
pip install optuna  # Hyperparameter optimization
pip install shap lightgbm  # Interpretability
pip install tabpfn  # TabPFN foundation model (optional but recommended)
```

### Basic Usage

**Run the Full Experiment (Notebook)**

1. Open `Synthetic_Data_for_Validation.ipynb` in Jupyter
2. Execute cells sequentially (or run all)
3. The notebook is self-contained with:
   - Data loading
   - GAN training/tuning
   - Calibration
   - Evaluation
   - Visualization

---

## Methodology Details

### Calibration Algorithm (Ridge Regression)

**Input:**
- M calibration models {h₁, ..., h_M}
- Synthetic data (X_synth, y_synth)
- Real validation data (X_real, y_real)
- Regularization λ = 0.5

**Per-Class Optimization:**

For each class c:

1. **Build Misclassification Matrix Q** (N × M):
   - Q[i, m] = 1 if model h_m misclassifies synthetic sample i of class c
   - Q[i, m] = 0 otherwise

2. **Compute Real Error Vector ε_r** (M × 1):
   - ε_r[m] = error rate of model h_m on real data of class c

3. **Solve Ridge Regression**:
   ```
   w* = argmin_w ||ε_r - Q^T w||² + λ||w||²
   ```
   Closed-form solution: `w = (Q Q^T + λI)^{-1} Q ε_r`

4. **Calibrated Error Estimation**:
   For new model h:
   - Build misclassification vector q_h (N × 1)
   - Estimated error: `ε_h ≈ (1/N) Σ w_i * q_h[i]`

**Output:** Weights w for all synthetic samples, calibrated error estimates

---

### Custom Model Architectures

Add your own models to `ModelSelectionFramework.get_model_architectures()`:

```python
from sklearn.ensemble import VotingClassifier
from dataclasses import dataclass

@dataclass
class ModelConfig:
    name: str
    model_class: Any
    params: Dict[str, Any]

# Custom ensemble
custom_config = ModelConfig(
    name='CustomEnsemble',
    model_class=VotingClassifier,
    params={
        'estimators': [
            ('rf', RandomForestClassifier(n_estimators=100)),
            ('gb', GradientBoostingClassifier(n_estimators=100)),
            ('lr', LogisticRegression(max_iter=1000))
        ],
        'voting': 'soft'
    }
)

# Add to evaluation
architectures.append(custom_config)
```

### SHAP Weight Analysis

```python
# After running experiments with analyze_shap=True
shap_analyzer = results['shap_analyzer']

# Feature importance
importance_df = shap_analyzer.get_feature_importance()
print(importance_df.head(10))

# Dependence plot for specific feature
shap_analyzer.plot_dependence('Age', interaction_feature='Weight')

# Waterfall explanation for a specific sample
shap_analyzer.plot_waterfall(sample_idx=0)

# Summary report
shap_analyzer.summary_report()
```

---

## Documentation

### Key Classes

#### `ExperimentRunner`
**Purpose:** Orchestrates complete experimental pipeline

**Key Methods:**
- `run_rss_with_intervals()`: Main experiment entry point
- `save_gan_model()`: Cache trained GAN
- `load_gan_model()`: Restore cached GAN
- `visualize_intervals()`: Generate all plots
- `print_summary_table()`: Print numerical results

#### `SyntheticDataGenerator`
**Purpose:** Generate and tune synthetic data

**Supported Methods:**
- `ctgan`: Conditional GAN
- `tvae`: Tabular VAE
- `gaussiancopula`: Statistical copula
- `tabpfn`: Foundation model (pre-trained)

**Key Methods:**
- `fit()`: Train generator with optional Optuna tuning
- `generate()`: Sample synthetic data
- `evaluate_synthetic_quality()`: Compute SWD, KS, correlation MAE

#### `SyntheticDataCalibrator`
**Purpose:** Calibrate synthetic samples via ridge regression

**Key Methods:**
- `fit()`: Solve ridge regression per class
- `get_sample_weights()`: Retrieve learned weights
- `evaluate_calibrated_error()`: Estimate model error on calibrated synthetic data

#### `EvaluationMetrics`
**Purpose:** Compute rank preservation and correlation metrics

**Key Methods:**
- `compute_rank_preservation_with_guarantees()`: Empirical + theoretical rank preservation
- `compute_spearman()`: Spearman correlation with p-value

#### `ShapWeightAnalyzer`
**Purpose:** Interpret calibration weights via SHAP

**Key Methods:**
- `explain()`: Compute SHAP values
- `plot_summary()`: Feature importance plot
- `plot_dependence()`: Feature interaction plot
- `get_feature_importance()`: Sorted feature importance table

---

**Related Papers:**
- Shoshan et al. (2023). "Synthetic Data for Model Selection." ICML.
- Hu et al. (2023). "Synthetic Data as Validation." IEEE Trans. Medical Imaging.

---


## Contact

**Gennadii Filatov**  
Master's Student, ITMO University  
Email: filatovgwork@gmail.com 

---

**Last Updated:** January 2026  
**Status:** Active Development (Master's Research work)
