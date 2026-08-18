# Adult Income Classification

## 1. Problem Statement

The objective of this project is to develop a machine learning classification system to predict whether an individual's annual income is **less than or equal to $50K (`<=50K`)** or **greater than $50K (`>50K`)** based on demographic and employment-related attributes.

The project implements and compares multiple machine learning classification algorithms and evaluates their performance using the following metrics:

- Accuracy
- AUC (Area Under the ROC Curve)
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

The evaluated models are:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest

The model with the best overall performance is selected as the final deployment model and integrated into a Streamlit application for prediction on uploaded test data.

## 2. Dataset Description

The project uses the **Adult Income / Census Income dataset** obtained from the UCI Machine Learning Repository.

The dataset contains demographic and employment-related information that is used to predict an individual's income category.

### Dataset Characteristics

- **Original number of instances:** 48,842
- **Number of original features:** 14
- **Target variable:** `income`
- **Classification type:** Binary Classification
- **Target classes:**
  - `<=50K`
  - `>50K`

The 14 input features are:

| Feature | Description |
|---|---|
| `age` | Age of the individual |
| `workclass` | Type of employment |
| `fnlwgt` | Final sampling weight |
| `education` | Education level |
| `education-num` | Numerical representation of education |
| `marital-status` | Marital status |
| `occupation` | Occupation type |
| `relationship` | Relationship status |
| `race` | Race |
| `sex` | Sex |
| `capital-gain` | Capital gains |
| `capital-loss` | Capital losses |
| `hours-per-week` | Number of hours worked per week |
| `native-country` | Country of origin |

### Data Cleaning

The dataset was cleaned before model training by:

- Normalizing the target labels to two classes: `<=50K` and `>50K`
- Handling missing values
- Handling question-mark values representing missing categorical information
- Removing duplicate records

After preprocessing and duplicate removal, the dataset contained **48,790 records**.

The cleaned target distribution was:

| Income Class | Count | Percentage |
|---|---:|---:|
| `<=50K` | 37,109 | 76.06% |
| `>50K` | 11,681 | 23.94% |

### Train-Test Split

The cleaned dataset was divided into training and testing sets.

- **Training samples:** 39,032
- **Testing samples:** 9,758
- **Training proportion:** approximately 80%
- **Testing proportion:** approximately 20%

Categorical features were encoded and numerical features were processed using a preprocessing pipeline before being provided to the machine learning models.

## 3. GitHub Repository

The complete source code, trained model, test dataset, notebook, requirements file, and Streamlit application are available in the GitHub repository.

**GitHub Repository:**  
[https://github.com/Kingswin/adult-income-classification-ml](https://github.com/Kingswin/adult-income-classification-ml)

## 4. Models Used

Five machine learning classification models were implemented and evaluated for the Adult Income Classification problem:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest

All models were trained using the same training dataset and evaluated on the same held-out test dataset to ensure a fair comparison.

### Model Comparison

The following metrics were used to compare the performance of the models:

- **Accuracy:** Proportion of correctly classified instances.
- **AUC:** Measures the model's ability to distinguish between the two income classes.
- **Precision:** Proportion of positive predictions that were actually positive.
- **Recall:** Proportion of actual positive instances correctly identified.
- **F1 Score:** Harmonic mean of precision and recall.
- **MCC:** Matthews Correlation Coefficient, which provides a balanced measure of binary classification performance.

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8520 | 0.9081 | 0.7304 | 0.6053 | 0.6620 | 0.5724 |
| Decision Tree | 0.8214 | 0.7587 | 0.6242 | 0.6378 | 0.6310 | 0.5132 |
| K-Nearest Neighbors | 0.8389 | 0.8667 | 0.6835 | 0.6092 | 0.6442 | 0.5420 |
| Gaussian Naive Bayes | 0.5990 | 0.8174 | 0.3672 | 0.9336 | 0.5271 | 0.3736 |
| **Random Forest** | **0.8558** | **0.9050** | **0.7289** | **0.6331** | **0.6777** | **0.5878** |

### Model Performance Observations

#### Logistic Regression

Logistic Regression achieved an accuracy of **85.20%** and the highest AUC of **0.9081** among the evaluated models. It also achieved the highest precision of **0.7304**. However, its recall of **0.6053** indicates that some of the `>50K` instances were not identified correctly.

#### Decision Tree

The Decision Tree achieved an accuracy of **82.14%** and an AUC of **0.7587**. Its recall of **0.6378** was slightly higher than Logistic Regression, but its overall performance was lower based on accuracy, AUC, F1 score, and MCC.

#### K-Nearest Neighbors

KNN achieved an accuracy of **83.89%** and an AUC of **0.8667**. Its performance was moderate across the evaluation metrics, but it did not outperform Logistic Regression or Random Forest overall.

#### Gaussian Naive Bayes

Gaussian Naive Bayes achieved the highest recall of **0.9336**, meaning it identified a large proportion of the `>50K` instances. However, its accuracy of **59.90%** and precision of **0.3672** were considerably lower than the other models. This indicates a high number of false-positive predictions.

#### Random Forest

Random Forest achieved the highest overall accuracy of **85.58%**, the highest F1 score of **0.6777**, and the highest MCC of **0.5878**. It also achieved a strong AUC of **0.9050** and precision of **0.7289**.

Based on the overall balance of the evaluation metrics, **Random Forest was selected as the final deployment model**.

## 5. Streamlit Application

The five trained classification models were integrated into a Streamlit web application with an interactive model selection dropdown. Users can select a model and upload the test dataset to generate predictions and evaluate the selected model.

The application provides:

- Model selection dropdown
- CSV test dataset upload
- Prediction summary
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)
- Classification report
- Confusion matrix
- Prediction results
- Downloadable prediction results

### Application Features

The Streamlit application provides the following functionality:

- Provides a model selection dropdown for all five trained classification models.
- Allows the user to upload a CSV test dataset.
- Validates the uploaded dataset structure.
- Separates the input features and target variable when the target is available.
- Loads the selected trained model dynamically.
- Generates income predictions using the selected model.
- Displays the prediction summary for:
  - `<=50K`
  - `>50K`
- Calculates and displays the following evaluation metrics:
  - Accuracy
  - AUC
  - Precision
  - Recall
  - F1 Score
  - Matthews Correlation Coefficient (MCC)
- Displays the classification report.
- Displays the confusion matrix.

### Streamlit Application Workflow

1. Select one of the five available classification models.
2. Upload the test dataset in CSV format.
3. The application validates the dataset structure.
4. The selected model generates income predictions.
5. The application displays the prediction summary and evaluation metrics.
6. The classification report and confusion matrix are displayed.
7. Prediction results can be downloaded as a CSV file.

### Final Deployment Model

All five trained models are available for selection and evaluation in the Streamlit application.

Based on the overall balance of the evaluation metrics, **Random Forest was selected as the final deployment model**.

Final test-set performance of the Random Forest model:

| Metric | Score |
|---|---:|
| Accuracy | 0.8558 |
| AUC | 0.9050 |
| Precision | 0.7289 |
| Recall | 0.6331 |
| F1 Score | 0.6777 |
| MCC | 0.5878 |

### Application Files

The Streamlit application uses the following files:

```text
app.py
requirements.txt
model/
├── logistic_regression_pipeline.joblib
├── decision_tree_pipeline.joblib
├── knn_pipeline.joblib
├── naive_bayes_pipeline.joblib
└── random_forest_pipeline.joblib
test_data.csv

```
### Streamlit Application Link

**Live Application:**  
[https://adult-income-classification-ml-r8ej4kk3rsxdeaipqxxawf.streamlit.app/](https://adult-income-classification-ml-r8ej4kk3rsxdeaipqxxawf.streamlit.app/)

## 6. Project Structure

The project repository is organized as follows:

```text
Assignment 2/
│
├── app.py
├── requirements.txt
├── README.md
├── test_data.csv
├── ML_Assignment_2.ipynb
│
└── model/
    ├── logistic_regression_pipeline.joblib
    ├── decision_tree_pipeline.joblib
    ├── knn_pipeline.joblib
    ├── naive_bayes_pipeline.joblib
    └── random_forest_pipeline.joblib
```