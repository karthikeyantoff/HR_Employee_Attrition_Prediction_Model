HR Employee Attrition Prediction using Logistic Regression

Project Overview

This project uses **Machine Learning** to predict whether an employee may leave a company or stay in the organization.

The model is trained using the **HR Employee Dataset** with the help of the:

* Logistic Regression Algorithm
* Scikit-learn
* Pandas
* Matplotlib

The project also visualizes the **Sigmoid Curve (Logistic Regression Best Fit Curve)**.

Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

Machine Learning Algorithm

Logistic Regression

This project uses:

# Logistic Regression

because the target column:

```text
left
```

contains:

```text
0 -> Employee stays
1 -> Employee leaves
```

This is a:

# Binary Classification Problem

---

# Dataset Features

| Feature               | Description                 |
| --------------------- | --------------------------- |
| satisfaction_level    | Employee satisfaction score |
| last_evaluation       | Last performance evaluation |
| number_project        | Number of projects          |
| average_montly_hours  | Monthly working hours       |
| time_spend_company    | Years in company            |
| Work_accident         | Work accident history       |
| promotion_last_5years | Promotion status            |
| Department            | Employee department         |
| salary                | Salary category             |
| left                  | Target column               |

---

# Data Preprocessing

The dataset contains string columns such as:

* Department
* salary

Machine Learning models cannot directly understand text values.

So categorical values are converted into numerical values using:

```python
astype('category').cat.codes
```

Example:

| salary | Encoded Value |
| ------ | ------------- |
| low    | 0             |
| medium | 1             |
| high   | 2             |

---

# Project Workflow

```text
Load Dataset
    ↓
Data Preprocessing
    ↓
Feature Selection
    ↓
Train-Test Split
    ↓
Model Training
    ↓
Prediction
    ↓
Accuracy Evaluation
    ↓
Sigmoid Curve Visualization
```

---

# Logistic Regression Sigmoid Curve

Logistic Regression uses the sigmoid function:

\sigma(x)=\frac{1}{1+e^{-x}}

The sigmoid function converts values into probabilities between:

```text
0 to 1
```

---

# Visualization

The project visualizes:

* Scatter Plot of Employee Data
* Logistic Regression Sigmoid Curve
* Employee Leave Prediction Trend

---

# Example Prediction

Input:

```python
[[0.7]]
```

Output:

```text
[1]
```

Meaning:

```text
Employee may leave the company
```

---

# Model Accuracy

The model accuracy is calculated using:

```python
accuracy_score()
```

This helps evaluate how well the model predicts employee attrition.

---

# Learning Outcomes

Through this project, you can learn:

* Machine Learning workflow
* Logistic Regression
* Binary Classification
* Data preprocessing
* Feature engineering
* Train-test splitting
* Sigmoid curve visualization
* Prediction and accuracy evaluation

---

# Future Improvements

* Add multiple ML algorithms
* Compare model performances
* Build Flask web application
* Deploy using Streamlit or Flask
* Add Deep Learning models
* Use larger HR datasets

---

# Author

TEAM:
    Nexus Forge
