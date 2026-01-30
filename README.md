# AutoFeatureSelector Tool

## Overview
This project implements an **Automatic Feature Selection Tool** that applies multiple feature selection techniques to a real-world dataset and identifies the most important features for predictive modeling.

The goal is to compare different feature selection approaches and automate the process of selecting optimal features.

---

## Feature Selection Methods Used

The tool includes the following feature selection techniques:

1. **Pearson Correlation**
   - Measures linear relationship between features and target variable

2. **Chi-Square Test**
   - Statistical test for feature relevance in classification problems

3. **Recursive Feature Elimination (RFE)**
   - Wrapper-based method that recursively removes less important features

4. **Embedded Methods**
   - Feature importance obtained during model training

5. **Tree-Based Methods**
   - Random Forest Feature Importance
   - LightGBM Feature Importance

---

## Dataset
- Source: (mention dataset source)
- Target Variable: (e.g., Overall rating / class label)
- Data preprocessing includes:
  - Handling missing values
  - Selecting numeric features
  - Removing irrelevant columns

---

## Approach
1. Load and preprocess the dataset
2. Apply individual feature selection methods
3. Rank and select top features from each method
4. Compare results across methods
5. Output selected features for downstream modeling

---

## Results
- Different methods select different subsets of features
- Tree-based methods capture non-linear relationships
- Statistical methods provide interpretable feature relevance

The tool allows flexible selection of feature selection strategies based on the problem type.

---

## What I Learned
- Practical implementation of multiple feature selection techniques
- Strengths and limitations of statistical vs model-based methods
- Importance of feature selection in improving model performance
- How to automate ML preprocessing steps into reusable tools

---

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- LightGBM

---

## Future Improvements
- Add cross-validation-based feature evaluation
- Support regression problems
- Add visualization for feature importance
