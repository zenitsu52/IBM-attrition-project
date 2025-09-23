# 👨‍💼 Employee Attrition Prediction

A machine learning solution to identify employees at risk of attrition using historical data, enabling a data-driven approach to workforce management.

## 📊 Project Overview

In today's competitive landscape, making decisions about employee termination or salary adjustments is extremely sensitive. This project uses a data-driven approach to predict potential employee attrition, helping companies retain top performers while managing workforce changes effectively.

### 🎯 Problem Statement

- **Objective**: Predict `Attrition` (whether an employee will leave or not).  
- **Evaluation Metric**: F1 Score (Weighted), Accuracy.  
- **Validation Strategy**: 80/20 train-test split.  
- **Industry Impact**: Allows for precise identification of at-risk employees, preventing the loss of high-performing talent and protecting the company’s reputation.

## 🔧 Technology Stack

- **Python 3.8+**  
- **Machine Learning**: Scikit-learn (Logistic Regression, Decision Tree, RandomForest, etc.), XGBoost.  
- **Data Processing**: Pandas, NumPy.  
- **Visualization**: Matplotlib, Seaborn.  
- **Additional**: imbalanced-learn.

## 📋 Quick Start

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn imbalanced-learn
```

### Running the Project

1. **Clone the repository**

```bash
git clone https://github.com/zenitsu52/IBM-attrition-project
cd IBM-attrition-project
```

2. **Download the dataset**
download the dataset from data directory and place `train.csv` and `test.csv` in the project root.

3. **Run the notebook**

```bash
jupyter notebook "main.ipynb"
```

4. **Execute all cells** – The notebook contains the complete pipeline:

- Data loading and exploratory data analysis.  
- Data cleaning and preprocessing.  
- Model training, comparison, and evaluation.  
- Hyperparameter tuning and final prediction.

## 🔍 Data Description

### Core Datasets

- **train.csv**: Historical employee data with the target variable.  
  - `Attrition`: Target variable (1 for attrition, 0 for no attrition).  
  - Contains 28 features like `Age`, `Department`, `JobSatisfaction`, `MonthlyIncome`, etc.

## ⚙️ Data Preprocessing & Feature Engineering

### 1. Data Cleaning

```python
# Handling duplicate rows
df.drop_duplicates(inplace=True)
# Dropping constant features
X = df.drop(['Attrition', 'Behaviour'], axis=1)
```

### 2. Categorical Feature Encoding

```python
# Converting categorical columns to numeric using OrdinalEncoder
from sklearn.preprocessing import OrdinalEncoder

oe = OrdinalEncoder()
df[categorical_cols] = oe.fit_transform(df[categorical_cols])
```

### 3. Feature Scaling

```python
# Normalizing features using Z-score normalization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
```

## 🤖 Model Architecture

### Primary Model: Logistic Regression

After comparing 12 different classifiers, **Logistic Regression** was selected for its optimal balance of accuracy and F1-score, aligning with the business goal of reliably identifying non-attrition cases.

```python
# Hyperparameter tuning with GridSearchCV
grid_clf = GridSearchCV(clf, param_grid[name], cv=5, scoring='f1_weighted')
grid_clf.fit(X_train, y_train)

# Best parameters found for Logistic Regression
# {'C': 10, 'class_weight': None, 'penalty': 'l1', 'solver': 'liblinear'}
```

### Key Features Used

- **Behavioral**: `OverTime`, `JobSatisfaction`, `EnvironmentSatisfaction`  
- **Demographic**: `Age`, `MaritalStatus`  
- **Career-based**: `TotalWorkingYears`, `JobLevel`, `YearsInCurrentRole`, `MonthlyIncome`

## 📈 Results & Performance

### Final Model Evaluation on Test Data

- **Validation**: 80/20 Train-Test Split.  
- **Performance**:

| Metric     | Class 0 (No Attrition) | Class 1 (Attrition) | Weighted Avg |
|-----------|-----------------------|-------------------|-------------|
| Precision | 0.91                  | 0.36              | 0.84        |
| Recall    | 0.92                  | 0.33              | 0.85        |
| F1-Score  | 0.91                  | 0.35              | 0.84        |
| **Accuracy** |                     |                   | **0.85**    |

### Key Insights

1. **Overtime is the Strongest Predictor**: Employees working overtime have the highest positive correlation (0.25) with attrition.  
2. **Loyalty Increases with Tenure**: `TotalWorkingYears`, `JobLevel`, and `YearsInCurrentRole` all show a strong negative correlation, indicating experienced employees are less likely to leave.  
3. **Satisfaction Matters**: Employees with low `JobSatisfaction` or `EnvironmentSatisfaction` show a higher probability of attrition.

## 🎯 Business Applications

### Operational Benefits

- **Targeted Retention**: Focus retention efforts on at-risk employees identified by the model.  
- **Improved Decision-Making**: Use data to support sensitive decisions during workforce reductions.  
- **Resource Allocation**: Optimize HR resources by identifying key attrition drivers.

### Strategic Value

- **Talent Management**: Retain high-performing, loyal employees.  
- **Risk Mitigation**: Proactively address factors leading to employee churn.  
- **Cost Savings**: Reduce costs associated with hiring and training new staff.

## 🔄 Pipeline Workflow

```
Raw Data → EDA → Data Cleaning (Duplicates, Constants) → Encoding →
Train-Test Split → Feature Scaling → Model Comparison →
Hyperparameter Tuning → Final Predictions → Performance Evaluation
```

## 🚧 Future Enhancements

### Technical Improvements

- [ ] Implement ensemble methods (e.g., Voting Classifier) with top models.  
- [ ] Use techniques like SMOTE to handle class imbalance for better attrition recall.  
- [ ] AutoML for more exhaustive hyperparameter optimization.

### Feature Extensions

- [ ] Engineer interaction features (e.g., `Age` and `JobLevel`).  
- [ ] Incorporate external economic data that might influence attrition.

### Production Deployment

- [ ] MLOps pipeline for continuous model training and monitoring.  
- [ ] Create a REST API for real-time attrition risk scoring.  
- [ ] Develop a dashboard for HR to visualize attrition trends and predictions.

## 👨‍💻 Author

**Name** : **Sahil Vikas Gawade**

- LinkedIn: https://www.linkedin.com/in/sahilgawade07/
- GitHub: https://github.com/zenitsu52

## 🙏 Acknowledgments

- Inspired by the need for data-driven HR solutions.

---

⭐ **If you found this project helpful, please give it a star!**  

📧 **Questions?** Feel free to open an issue or reach out directly.