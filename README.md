
# NANVYRA
### Intelligent Financial Security

**Next-Generation AI Risk & Vigilance Analytics**

NANVYRA is an AI-powered credit card fraud detection application that uses XGBoost machine learning to identify potentially fraudulent transactions and provide risk analytics through an interactive Streamlit dashboard.

## Project Overview

Credit card fraud is a major challenge in digital financial transactions. NANVYRA aims to help identify suspicious transactions by analyzing transaction features and estimating their probability of being fraudulent.

## Key Features

- AI-powered fraud prediction using XGBoost
- CSV-based transaction upload
- Fraud probability and risk scoring
- High, Medium and Low risk classification
- Interactive transaction analytics
- Transaction filtering and inspection
- Downloadable prediction reports

## Technologies Used

- Python
- XGBoost
- Scikit-learn
- Imbalanced-learn (SMOTE during model training)
- Pandas
- NumPy
- Streamlit
- Plotly

## Machine Learning Workflow

1. Dataset loading and preprocessing
2. Handling missing and invalid values
3. Feature scaling
4. Addressing class imbalance using SMOTE
5. XGBoost model training
6. Model export and integration
7. Fraud prediction and risk analysis

## Live Application

**Explore NANVYRA:** [Launch Live Application](https://nanvyra.streamlit.app)

Experience AI-powered credit card fraud detection through the interactive NANVYRA dashboard.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Nandika-22/NANVYRA-Credit-Card-Fraud-Detection.git
```

### 2. Open the project folder

```bash
cd NANVYRA-Credit-Card-Fraud-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## Model Information

- Algorithm: XGBoost Classifier
- Class imbalance handling: SMOTE during training
- Prediction output: Fraud probability
- Decision threshold: 0.5

## Important Note

NANVYRA is an educational machine learning project and a decision-support demonstration. Predictions are model estimates and should not be treated as confirmed fraud or used as the sole basis for financial decisions.

## Developer

**Nandika R**

AI & Data Science

---

*NANVYRA — Intelligent Financial Security*
