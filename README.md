# Titanic_dataset_analysis_and_survival_prediction
A brief analysis and prediction of the titanic dataset

# Titanic Survival Prediction (Logistic Regression)

## Project Overview
This project aims to predict passenger survival on the Titanic dataset using machine learning. Multiple models were evaluated, with **Logistic Regression emerging as the best-performing model** due to its strong generalisation on this small, structured dataset.

---

## Exploratory Data Analysis (EDA)

Key insights derived from the dataset:

- **Gender effect**: Women had significantly higher survival rates than men  
- **Passenger class**: 1st class passengers were more likely to survive  
- **Fare relationship**: Higher ticket fares correlated with higher survival  
- **Family size**: Smaller families had better survival chances  
- **Titles (from names)**:
  - "Mr" - low survival  
  - "Mrs", "Miss" - higher survival  
  - "Master" - children (high survival)
- **Children**: Younger passengers had higher survival rates  

These insights show strong linear relationships, making Logistic Regression a suitable model.

---

##  Feature Engineering

###  Created Features
- **Title extraction** from Name (Mr, Mrs, Miss, Master, Rare)
- **FamilySize** = SibSp + Parch
- **IsAlone** = indicator for solo travellers
- **HasCabin** = derived from Cabin availability

### Feature Grouping
- Gender proxy: Mr vs Mrs vs Miss  
- Age proxy: Master - children  
- Social status: Rare titles  

### Dropped Features
- PassengerId, Name, Ticket, Cabin, SibSp, Parch, Sex
  
## Preprocessing Pipeline

- Numerical features - `StandardScaler`
- Categorical features - `OneHotEncoder`
- Implemented using **Pipeline** to prevent data leakage
- Evaluated using **K-Fold Cross Validation**

##  Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|------|----------|----------|--------|----------|---------|
| Logistic Regression | **0.829** | **0.800** | **0.757** | **0.773** | **0.869** |
| Random Forest | 0.807 | 0.770 | 0.728 | 0.742 | 0.867 |
| XGBoost | 0.808 | 0.773 | 0.714 | 0.739 | 0.851 |
| Decision Tree | 0.764 | 0.689 | 0.714 | 0.699 | 0.755 |

- Logistic Regression performed best overall.

## Why Logistic Regression Wins

- Dataset is relatively small. Simple models perform well on small, structured datasets
- Strong linear relationships:
  - Sex / Title
  - Pclass
  - Fare
- Lower risk of overfitting
- High interpretability
- Feature engineering > model complexity

## Feature Importance (Logistic Regression)

Top predictors:
- **Title_Mr** - strong negative effect  
- **Title_Mrs** - strong positive effect  
- **Title_Rare** - negative  
- **Title_Master** - positive  
- **FamilySize** - negative  
- **Pclass** - negative  
- **Age** - negative  
- **HasCabin** - positive

### Feature importance Interpretation
- Titles are the strongest predictors (capture gender, age, status)
- Higher class and fare increase survival probability
- Larger families reduce survival likelihood

##  Model Evaluation

### Classification Report

Accuracy: 0.82
           precision  recall  f1-score

Did Not Survive   0.85     0.87     0.86
Survived          0.78     0.75     0.76

### Insights from confusion Matrix

- Model predicts **non-survival better than survival**
- More false negatives than false positives
- Slight bias toward predicting death

## Prediction Distribution Comparison

| Category | Dataset | Model |
|----------|--------|------|
| Did Not Survive | 266 | 248 |
| Survived | 152 | 170 |

### Interpretation
- Model predicts more survivors 
- Slight bias toward survival prediction

## Possible future improvements

- Classification threshold optimisation
- Class weighting
- Ensemble methods
