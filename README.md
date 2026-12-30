# Analysis Of Schizophrenia Disease In the Human Brain Using Functional Magnetic Resonance Imaging

## Overview

This project investigates schizophrenia-related patterns in the human brain using resting-state functional Magnetic Resonance Imaging (fMRI) and machine learning.

The project focuses on extracting meaningful brain connectivity features from fMRI data and evaluating machine learning models for schizophrenia versus healthy-control classification.

This is a research and machine-learning project and is not intended to provide clinical diagnosis.

## Objective

The main objectives are to:

- Process resting-state fMRI data
- Extract brain-region-level features
- Construct functional connectivity features
- Identify informative connectivity patterns
- Train multiple machine learning models
- Compare model performance
- Evaluate classification results
- Apply explainable AI techniques to understand important features

## Dataset

The project uses the OpenNeuro dataset:

**Dataset:** ds001461 — rsfMRI Comorbidity: Smoking and Schizophrenia

Source:

https://openneuro.org/datasets/ds001461

The dataset will be downloaded separately and will not be included in this GitHub repository because raw neuroimaging files are large.

## Methodology

The project follows these major stages:

1. Dataset acquisition and verification
2. Subject and diagnosis table creation
3. fMRI preprocessing
4. Brain atlas / ROI extraction
5. Functional connectivity calculation
6. Feature engineering
7. Feature selection
8. Machine learning
9. Model evaluation
10. Explainable AI
11. Results visualization

## Machine Learning Models

The following models will be evaluated:

- Logistic Regression
- Support Vector Machine
- Random Forest
- XGBoost

## Evaluation Metrics

Models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Sensitivity
- Specificity
- Confusion Matrix

## Explainable AI

Feature importance and explainability techniques will be used to identify brain connectivity features that contribute most to model predictions.

SHAP will be explored for model interpretation where appropriate.

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- NiBabel
- Nilearn
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Pytest

## Project Structure

```text
Schizophrenia-FMRI-ML/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── build_subject_table.py
│   ├── preprocessing.py
│   ├── extract_roi.py
│   ├── functional_connectivity.py
│   ├── feature_selection.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── explain_model.py
│
├── models/
├── results/
│   ├── figures/
│   └── tables/
│
├── notebooks/
├── tests/
├── docs/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore