# Explainable AI System for High-Risk Decision Making

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.ai)
[![SHAP](https://img.shields.io/badge/SHAP-0.43+-red.svg)](https://shap.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive machine learning system designed for high-risk decision scenarios with integrated explainability, bias detection, and fairness analysis. Enable transparent predictions and informed, trustworthy decision-making.

![Explainable AI](https://via.placeholder.com/800x400/1a1a2e/eee?text=Explainable+AI+System)

## 🎯 Features

- **XGBoost Classification** - High-performance gradient boosting for accurate predictions
- **SHAP Explainability** - Global and local feature importance with visual explanations
- **Bias Detection** - Comprehensive fairness analysis across protected attributes
- **Multiple Use Cases** - Credit risk, medical diagnosis, hiring decisions
- **Beautiful Reports** - Auto-generated HTML reports with visualizations
- **Production Ready** - Modular design with configuration management

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Input Data                              │
│            (CSV, DataFrame, Sample Generators)              │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  Data Preprocessing                          │
│     (Imputation, Encoding, Scaling, Train/Test Split)       │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  XGBoost Training                            │
│        (Cross-Validation, Hyperparameters, Metrics)         │
└─────────────────────┬───────────────────────────────────────┘
                      │
         ┌────────────┴────────────┐
         ▼                         ▼
┌─────────────────┐      ┌─────────────────┐
│ SHAP Explainer  │      │ Bias Detector   │
│ Global/Local    │      │ Fairness Metrics│
│ Importance      │      │ Recommendations │
└────────┬────────┘      └────────┬────────┘
         │                        │
         └───────────┬────────────┘
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Report Generator                            │
│            (HTML, JSON, Text Summaries)                      │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
explainable-ai-system/
├── src/
│   ├── __init__.py
│   ├── main.py               # CLI entry point
│   ├── pipeline.py           # End-to-end pipeline
│   ├── data_preprocessing.py # Data handling
│   ├── model_trainer.py      # XGBoost training
│   ├── shap_explainer.py     # SHAP explanations
│   ├── bias_detector.py      # Fairness analysis
│   ├── report_generator.py   # HTML reports
│   └── utils.py              # Utilities
├── config/
│   └── config.yaml           # Configuration
├── tests/
│   └── test_explainable_ai.py
├── reports/                  # Generated reports
├── models/                   # Saved models
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/sumittkolhe/explainable-ai-system.git
   cd explainable-ai-system
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Usage

**Run credit risk demo:**
```bash
python src/main.py --demo credit
```

**Run medical diagnosis demo:**
```bash
python src/main.py --demo medical
```

**Run hiring decision demo:**
```bash
python src/main.py --demo hiring
```

**Use custom data:**
```bash
python src/main.py --data your_data.csv --target outcome --protected gender race
```

## 📊 Demo Scenarios

### 1. Credit Risk Assessment
Predict loan default probability with explanations:
- Features: income, credit score, debt-to-income ratio, employment
- Protected attributes: gender
- Output: Default probability with key factors

### 2. Medical Diagnosis
Heart disease risk prediction:
- Features: BMI, blood pressure, cholesterol, smoking status
- Protected attributes: gender, race
- Output: Risk assessment with contributing factors

### 3. Hiring Decisions
Candidate evaluation support:
- Features: experience, skills score, interview performance
- Protected attributes: gender, age
- Output: Hiring likelihood with explanation

## ⚙️ Configuration

Edit `config/config.yaml`:

```yaml
model:
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1

explainability:
  shap:
    max_display: 20
    background_samples: 100

fairness:
  protected_attributes: ['gender', 'race', 'age_group']
  disparity_threshold: 0.1

risk:
  high_risk_threshold: 0.7
  medium_risk_threshold: 0.4
```

## 📈 Fairness Metrics

The system evaluates:

| Metric | Description |
|--------|-------------|
| **Demographic Parity** | Equal positive prediction rates across groups |
| **Equal Opportunity** | Equal true positive rates across groups |
| **Equalized Odds** | Equal TPR and FPR across groups |
| **Predictive Parity** | Equal precision across groups |

## 🔍 Explainability Features

### Global Explanations
- Overall feature importance ranking
- Feature interaction analysis
- Model behavior summary

### Local Explanations
- Per-prediction feature contributions
- SHAP waterfall plots
- Human-readable explanation text

### Visualizations
- Summary bar/beeswarm plots
- Waterfall diagrams
- Force plots (interactive HTML)

## 📄 Generated Reports

The system generates comprehensive HTML reports including:
- Model performance metrics
- Feature importance rankings
- Bias analysis results
- Sample prediction explanations
- Actionable recommendations

## 🧪 Testing

Run tests:
```bash
python -m pytest tests/ -v
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push to branch
5. Open a Pull Request

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 🙏 Acknowledgments

- [SHAP](https://github.com/slundberg/shap) - Shapley Additive Explanations
- [XGBoost](https://xgboost.ai/) - Gradient Boosting
- [scikit-learn](https://scikit-learn.org/) - Machine Learning

## 📧 Contact

**Sumit Kolhe**
- GitHub: [@sumittkolhe](https://github.com/sumittkolhe)

---

<p align="center">
  Made with ❤️ for Transparent & Trustworthy AI
</p>
