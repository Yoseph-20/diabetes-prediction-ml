# Diabetes Prediction Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Framework](https://img.shields.io/badge/Streamlit-Deployment-red.svg)](https://streamlit.io/)

##  Project Overview
This project implements an end-to-end machine learning pipeline to predict diabetes in patients using the **Pima Indians Diabetes Dataset**. The goal is to support clinical decision-making by identifying high-risk patients using clinical and demographic features.

A **clinical-first approach** is adopted, prioritizing **Recall** to minimize false negatives and reduce the risk of undiagnosed diabetes cases.

##  Table of Contents
- Installation & Setup  
- Project Structure  
- Exploratory Data Analysis  
- Data Preprocessing  
- Evaluation Results  
- Key Findings  
- Final Report  
- License  

##  Installation & Setup

### Clone the repository
```bash
git clone https://github.com/your-username/diabetes-prediction.git
cd diabetes-prediction

Install dependencies
pip install -r requirements.txt

Run the Streamlit application
streamlit run app/main.py

Project Structure
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── models/
├── src/
├── app/
├── docs/
│   └── final_report.pdf
├── requirements.txt
└── README.md

📊 Exploratory Data Analysis

Key insights from EDA include:

Detection of hidden missing values represented as zeros

Right-skewed distributions in Age and Insulin

Strong correlation between Glucose and diabetes outcome

Increased risk when Glucose interacts with Age and BMI

These findings guided preprocessing and feature engineering decisions.

🛠 Data Preprocessing

The preprocessing pipeline includes:

Median imputation for invalid zero values

IQR-based Winsorization for outlier handling

Feature engineering using an interaction term (Age_Glucose)

Random Oversampling to address class imbalance

📈 Evaluation Results

The final Random Forest model was evaluated on a 20% hold-out test set.

Metric	Value
Accuracy	0.85
Recall	0.84
Precision	0.81
F1-Score	0.82
ROC-AUC	0.89

The model achieves a low false-negative rate, which is critical for medical screening tasks.

🔍 Key Findings

Glucose is the most influential predictor

Random Forest outperforms Logistic Regression by modeling non-linear relationships

Preprocessing and class balancing had the greatest impact on recall performance

📄 Final Report

For a comprehensive analysis including methodology, visualizations, and clinical recommendations, view the full report: [full report](docs/final_report.pdf).

