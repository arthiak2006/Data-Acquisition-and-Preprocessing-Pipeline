# Data Acquisition and Management Pipeline (Python-Based Data Science Project)

A comprehensive, end-to-end blueprint and Python implementation for acquiring, cleaning, preprocessing, and governing datasets in a production-ready Data Science workflow.

---

## 📋 Project Overview
Acting as a **Data Science Project Coordinator**, this repository outlines best practices for handling data across the entire lifecycle—from identifying ethical public data sources to building leak-free Scikit-Learn preprocessing pipelines and enforcing automated schema governance.

### Key Objectives
* **Public Data Sourcing:** Comparative evaluation of open data repositories (Kaggle, UCI, Data.gov, World Bank, Hugging Face).
* **Ethical & Legal Compliance:** Built-in safeguards for GDPR/DPDP compliance, PII anonymization, robots.txt adherence, and API rate limiting.
* **Leak-Free Python Preprocessing:** Automated imputation, outlier handling, robust scaling, and categorical encoding using `Pandas` and `Scikit-Learn`.
* **Data Governance:** Reproducibility and data quality assurance using `Parquet`, `Pandera`, and `DVC`.

---

## 🔄 End-to-End Data Pipeline Architecture

```
[1. Data Acquisition] ──> [2. Raw Storage (Immutable)] ──> [3. Data Cleaning & Validation]
       │                                                                │
       ▼                                                                ▼
 (APIs, Open Portals,                                         (Deduplication, PII Masking,
  GDPR/DPDP Check)                                             IQR Outlier Capping)
                                                                        │
[5. Model-Ready Data] <── [4. Preprocessing Pipeline] <─────────────────┘
       │                             │
       ▼                             ▼
 (Versioned Parquet          (Train/Test Split, SimpleImputer,
  via DVC & Pandera)          RobustScaler, OneHotEncoder)
```

---

## 📊 Public Data Sources Evaluated

| Data Source | Domain / Data Types | Access Method | Licensing & Compliance | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle Datasets** | Tabular, Image, NLP | Kaggle API (`kagglehub`) / CLI | CC BY-SA, MIT, ODbL | Rapid prototyping & benchmarking |
| **UCI ML Repository** | Clean Tabular & Multivariate | `ucimlrepo` Python package / HTTP | Creative Commons (CC BY 4.0) | Classical ML algorithm validation |
| **Data.gov** | Government, Healthcare, Civic | REST APIs, CSV/JSON bulk downloads | Public Domain (U.S. Gov) | Policy analysis & socio-economic modeling |
| **World Bank Open Data** | Global Economic & Climate | `wbdata` / `wbgapi` Python APIs | CC BY 4.0 | Macroeconomic time-series forecasting |
| **Hugging Face Datasets** | NLP, Audio, Multimodal | `datasets` library (streaming) | Apache 2.0, MIT, CC | Large-scale deep learning & fine-tuning |

---

## 🗂️ Recommended Repository Structure

```text
Data-Acquisition-and-Preprocessing-Pipeline/
│
├── README.md                  # Project overview, architecture, and setup guide
├── preprocessing_pipeline.py  # Executable Python data cleaning & preprocessing script
├── requirements.txt           # Required Python dependencies
└── docs/
    └── Data_Acquisition_Management_Plan_Report.pdf  # Full 6-page project report
```

---

## 🚀 Quick Start & Usage

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn
```

### 2. Run the Preprocessing Pipeline
```bash
python preprocessing_pipeline.py
```

### What the Script Does:
1. Generates a realistic synthetic raw dataset containing missing values, duplicate records, outliers, and PII columns.
2. Removes exact duplicates and hashes sensitive PII fields (`customer_email`) using SHA-256.
3. Splits data into **Train (80%)** and **Test (20%)** sets *before* fitting transformers to prevent data leakage.
4. Applies `SimpleImputer`, `RobustScaler`, and `OneHotEncoder` via Scikit-Learn's `ColumnTransformer`.

---

## 📄 Full Project Report
For detailed strategy tables, visual pipeline diagrams, data quality charts, and governance frameworks, refer to the complete project documentation (`Data_Acquisition_Management_Plan_Report.pdf`).
