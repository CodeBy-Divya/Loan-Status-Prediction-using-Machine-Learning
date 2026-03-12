
# Loan Status Prediction using Machine Learning

## 📌 Project Overview

This project builds a **Loan Status Prediction System** using **Machine Learning**.
The goal is to predict whether a loan application will be **approved or rejected** based on applicant information such as income, education, marital status, and property area.

The model uses a **Support Vector Machine (SVM)** algorithm to classify loan applications.

---

## 📂 Dataset

The dataset contains information about loan applicants. Each row represents one applicant.

### Important Features

| Feature           | Description                       |
| ----------------- | --------------------------------- |
| Loan_ID           | Unique loan application ID        |
| Gender            | Applicant gender                  |
| Married           | Marital status                    |
| Dependents        | Number of dependents              |
| Education         | Education level                   |
| Self_Employed     | Employment status                 |
| ApplicantIncome   | Income of applicant               |
| CoapplicantIncome | Income of co-applicant            |
| LoanAmount        | Loan amount requested             |
| Loan_Amount_Term  | Loan repayment period             |
| Credit_History    | Credit history of applicant       |
| Property_Area     | Area type (Urban/Semiurban/Rural) |
| Loan_Status       | Loan approved (Y) or rejected (N) |

---

## ⚙️ Technologies Used

* Python
* NumPy
* Pandas
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## 🔄 Project Workflow

### 1️⃣ Import Libraries

Libraries such as **NumPy, Pandas, Seaborn, and Scikit-learn** are imported for data processing, visualization, and model building.

---

### 2️⃣ Data Collection

The dataset is loaded using:

```python
loan_dataset = pd.read_csv('dataset.csv')
```

---

### 3️⃣ Data Preprocessing

Steps performed:

* Handling missing values using `dropna()`
* Label encoding categorical variables
* Converting categorical data into numerical values
* Replacing special values like `3+` dependents

Example:

```python
loan_dataset.replace({"Loan_Status":{'N':0,'Y':1}}, inplace=True)
```

---

### 4️⃣ Data Visualization

Seaborn is used to visualize relationships between features and loan status.

Example:

```python
sns.countplot(x='Education', hue='Loan_Status', data=loan_dataset)
```

This helps understand how education level affects loan approval.

---

### 5️⃣ Feature Selection

Input features and target variable are separated.

```python
X = loan_dataset.drop(columns=['Loan_ID','Loan_Status'], axis=1)
Y = loan_dataset['Loan_Status']
```

---

### 6️⃣ Train-Test Split

The dataset is split into **training and testing data**.

```python
train_test_split(X, Y, test_size=0.1, stratify=Y, random_state=2)
```

* 90% training data
* 10% testing data

---

### 7️⃣ Model Training

The model used is **Support Vector Machine (SVM)** with a **linear kernel**.

```python
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)
```

---

### 8️⃣ Model Evaluation

Accuracy is calculated for both training and testing datasets.

```python
accuracy_score(Y_test, X_test_prediction)
```

Outputs:

* Training Accuracy
* Testing Accuracy

---

## 📊 Results

The trained SVM model predicts loan approval with good accuracy on both training and test data.

Example output:

```
Accuracy on training data : 0.80+
Accuracy on test data : 0.78+
```

---

## 🔮 Predictive System

The trained model can be used to **predict loan approval for new applicants** by providing their details as input.

Example workflow:

1. Input applicant data
2. Preprocess input
3. Pass input to trained model
4. Model predicts **Loan Approved (1) or Rejected (0)**

---

## 🚀 How to Run the Project

### Step 1

Install required libraries:

```bash
pip install numpy pandas seaborn scikit-learn
```

### Step 2

Run the Python script or Jupyter Notebook.

### Step 3

Load the dataset file:

```
dataset.csv
```

