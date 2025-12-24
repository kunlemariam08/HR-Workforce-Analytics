# TechCrush Capstone Project

# HR-Workforce-Analytics
Predicting Employee Attrition Using Machine Learning: A Data Science Case Study


**Introduction**
As they say, action and reaction are equal and opposite. Every time an employee leaves a company, there’s lost knowledge, disrupted teams, recruitment costs, and training time for new hires. It could be expensive and exhausting for the company.

So, what if we could predict who’s likely to leave before they do?

That’s exactly what our team set out to achieve! We aim to build a predictive model that identifies employees at risk of leaving, allowing HR to take proactive steps like promotions, salary reviews, or better work-life balance initiatives.

**Aim & Objective**
To build and train a machine learning model capable of predicting employee attrition based on the available HR data and uncover key factors influencing why employees stay or leave.
To deploy the model through a web application for real-time access.
Data Source
Dataset: IBM HR Analytics Employee Attrition Dataset

We sourced our dataset from Kaggle, containing 1,470 employee records with features such as age, salary, work-life balance, overtime, environmental satisfaction, and education (all potential influencers of long-term retention).

Project Structure and Alignment with the Data Science Process
The Employee Attrition Prediction project was executed in five main phases — four for development and one for presentation and reporting.

Phase 1: Data Loading & Inspection (Understanding the Problem, Data Gathering, cleaning and validation)
The team defined the problem, predicting employee attrition , and gathered data from Kaggle’s IBM HR Analytics dataset. Initial inspection helped understand data structure, completeness, and types.

Phase 2: Exploratory Data Analysis (EDA)
Relationships between variables such as Age, Job Role, Monthly Income, and Overtime were explored using visualizations. Insights showed, for example, those working overtime were more likely to leave.

Phase 3: Data/Feature Preprocessing
Irrelevant columns were dropped, missing values checked, and categorical variables encoded. Numeric data was standardized to prepare for modeling.

Phase 4: Model Building & Evaluation
Five models — Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost were trained and compared. Logistic Regression achieved the best overall performance.

Phase 5: Presentation & Medium Reporting
The final phase focused on summarizing insights for stakeholders. A Medium article and presentation were prepared, and the model was successfully deployed using Streamlit for real-time HR decision support.

Phase 1: Data Loading & Inspection (Understanding the Problem & Data Gathering)
Before diving into building predictive models, it was essential to understand the dataset and define the problem clearly. The goal of this phase was to identify and inspect the dataset that would help predict whether an employee is likely to leave the company (Attrition = Yes) or stay (Attrition = No).

Our dataset was obtained from Kaggle’s IBM HR Analytics Employee Attrition & Performance — a popular dataset used for workforce analytics. It contains information about 1,470 employees and 35 features covering demographic, job-related, and satisfaction-based attributes. In this phase, we have three main objectives:

To understand the structure and content of the dataset.
To identify the number of records, feature types, and missing values.
To check for columns with single unique values or those that can be removed before modeling.
We started by importing the necessary libraries for data manipulation, visualization, and machine learning.

# import required libraries for task
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)  # Show all columns in output

# Scikit-learn utilities
import sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_curve, roc_auc_score
from imblearn.over_sampling import SMOTE
from collections import Counter

# XGBoost libraries
import xgboost
from xgboost import XGBRegressor, XGBClassifier

import warnings
warnings.filterwarnings('ignore')
Loading the Dataset
The next step we took was to load the dataset into our code. To ensure reproducibility, the dataset was downloaded directly from Kaggle using the kagglehub library. This prevents dependency on a local system and allows consistent access to the dataset within Google Colab.

# import the attrition dataset from Kaggle
import kagglehub

path = kagglehub.dataset_download("pavansubhasht/ibm-hr-analytics-attrition-dataset")
print("Path to dataset files:", path)

# Construct path to the CSV file
csv_file_path = f"{path}/WA_Fn-UseC_-HR-Employee-Attrition.csv"

df = pd.read_csv(csv_file_path)
Output from import the attrition dataset from Kaggle

Press enter or click to view image in full size

Inspecting the Dataset

# Display the first few rows of the DataFrame
df.head(10)
Each row represents an employee, with features such as Age, Attrition, MonthlyIncome, and WorkLifeBalance.

Press enter or click to view image in full size

Understanding Encoded Columns
From Kaggle, certain features like Education, EnvironmentSatisfaction, and JobSatisfaction are represented numerically. Their meanings are as follows:

Education:
1: Below College, 2: College, 3: Bachelor, 4: Master, 5: Doctor

EnvironmentSatisfaction / JobSatisfaction / RelationshipSatisfaction:
1: Low, 2: Medium, 3: High, 4: Very High

WorkLifeBalance:
1: Bad, 2: Good, 3: Better, 4: Best

Dataset Dimensions
We checked the overall shape of the dataset to understand its size.

df.shape

This shows that the dataset contains 1,470 rows and 35 columns.

Data Overview
To understand the types of features and their data completeness, the .info() method was used.

df.info()
Output

Press enter or click to view image in full size

Press enter or click to view image in full size

All 35 columns have no missing values, which means the dataset is complete and clean in terms of null entries.

Checking for Missing Values
df.isna().sum()
All columns returned 0 — confirming there are no missing values.

Output
Press enter or click to view image in full size

Press enter or click to view image in full size

Statistical Summary
To get an overview of the numerical features:

df.describe().T
This summary provides key statistical insights such as mean, standard deviation, and range for numeric columns like Age, MonthlyIncome, and YearsAtCompany.

Press enter or click to view image in full size

Statistical Summary of Data
Unique Value Checks
We checked for columns that have only one unique value, as they do not add predictive power and can be dropped in later phases.

df["EmployeeCount"].value_counts()
df["Over18"].value_counts()
df["StandardHours"].value_counts()

Insights from Phase 1 (Understanding the problem, data loading and inspection)
The dataset is complete with no missing or null values.
The following columns datatype are in categorical form (object), it should be encoded before inputted into the ML algorithms — BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, Over18, OverTime
There are 26 numerical and 9 categorical features.
The dataset contains 1470 rows and 37 columns
Columns such as EmployeeCount, Over18, and StandardHours have a single unique value and can be removed.
The target variable (Attrition) is categorical and will be encoded before modeling.
The dataset is well-structured for the next phase: Exploratory Data Analysis (EDA).
Phase 2: Exploratory Data Analysis (EDA)
(Understanding Employee Behaviour & Key Attrition Drivers)

After confirming the dataset was clean and complete, we moved to Exploratory Data Analysis (EDA) . This is an essential phase that helps uncover hidden trends, relationships, and patterns among employees that could explain why some stay while others leave.

Become a member
The primary goal of this phase was to:

Understand the distribution of the target variable (Attrition)
Identify demographic and work-related factors that might influence employee attrition
Visualize patterns to aid feature selection and modeling in later stages
Attrition Distribution
We started by examining how many employees stayed versus those who left.

Observation:
1233 employees (≈ 83.9%) stayed
237 employees (≈ 16.1%) left


This shows that employee attrition is relatively low, but still significant enough to impact company performance.

Press enter or click to view image in full size

Percentage of Employees Who Resigned
total = len(df)
employee_resign = df["Attrition"].value_counts().get("Yes", 0)
employee_resign_percentage = (employee_resign / total) * 100
print(f"Percentage of employees who resigned: {employee_resign_percentage:.2f}%")
Result: From the image above, it is clear that 16.12% of employees resigned.
This imbalance in the target variable (Attrition) highlights a class imbalance problem that will need addressing during model training.

Age Distribution
To understand the age structure of employees:

mean = np.mean(df["Age"])
median = np.median(df["Age"])

plt.figure(figsize=(8,6))
sns.histplot(data=df, x="Age", bins=20, edgecolor="black", color='brown', kde=True, alpha=0.4)
plt.axvline(mean, color="black", linestyle="--", linewidth=1.8, label=f"Avg: {mean:.1f}")
plt.axvline(median, color="blue", linestyle="--", linewidth=1.8, label=f"Median: {median:.1f}")
plt.legend()
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Employees")
plt.show()
Press enter or click to view image in full size

Age histogram with average and median lines
The bell-shaped curve is slightly right-skewed, showing that most employees are aged 30–40, but attrition is more concentrated among younger employees (20–30 years).

Gender and Attrition
ax = sns.countplot(data=df, x='Gender', hue='Attrition', palette={'No': '#000080', 'Yes': '#964b00'})
plt.title('Attrition vs Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Employees')

for container in ax.containers:
    ax.bar_label(container, fmt='%d', fontsize=10)
plt.tight_layout()
plt.show()

Bar chart: Attrition by gender
From the plot, male employees show a higher attrition rate than female employees, suggesting possible differences in job expectations or satisfaction.

Department Distribution
df["Department"].value_counts()
Output:
Research & Development: 961
Sales: 446
Human Resources: 63

This shows that R&D is the largest department, followed by Sales, which aligns with most corporate workforce structures.

Overtime and Attrition
overtime_count = df["OverTime"].value_counts().get("Yes", 0)
overtime_percentage = (overtime_count / total) * 100
print(f"Percentage of employees who worked overtime: {overtime_percentage:.2f}%")

ax = sns.countplot(data=df, x='OverTime', hue='Attrition', palette={'No': '#000068', 'Yes': '#FF0000'})
plt.title('Attrition vs OverTime')
plt.xlabel('OverTime')
plt.ylabel('Number of Employees')

for container in ax.containers:
    ax.bar_label(container, fmt='%d', fontsize=10)
plt.tight_layout()
plt.show()

Bar chart: Attrition vs Overtime
Insight: Employees who work overtime are significantly more likely to resign. Work-life imbalance appears to be a key attrition driver.

Attrition by Job Role
plt.figure(figsize=(8,6))
sns.countplot(data=df, x='JobRole', hue='Attrition', palette={'No': '#3d3d3d', 'Yes': '#633e19'})
plt.title('Attrition vs Job Role')
plt.xticks(rotation=90)
plt.show()
Press enter or click to view image in full size

Bar chart: Attrition vs JobRole
Certain roles such as Laboratory Technicians and Sales Executives show notably higher turnover rates, possibly due to workload or limited growth opportunities.

Attrition and Monthly Income
plt.figure(figsize=(8,6))
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome', palette={'No': '#717882', 'Yes': '#633e19'})
plt.title('Attrition vs Monthly Income')
plt.xlabel('Attrition')
plt.ylabel('Monthly Income')
plt.show()
Press enter or click to view image in full size

Boxplot: Attrition vs Monthly Income
Employees with lower monthly incomes tend to leave more often, indicating that salary dissatisfaction could be a major factor.

Attrition vs Distance from Home
plt.figure(figsize=(8,6))
sns.boxplot(data=df, x='Attrition', y='DistanceFromHome', palette={"No": "#7c5168", "Yes": "#d3a1ff"})
plt.title('Attrition vs Distance From Home')
plt.xlabel('Attrition')
plt.ylabel('Distance From Home')
plt.show()
Press enter or click to view image in full size

Boxplot: Attrition vs DistanceFromHome
Those who live farther from the office are slightly more likely to resign possibly due to stress and transportation challenges.

Attrition by Department
plt.figure(figsize=(8,6))
ax = sns.countplot(data=df, x="Department", hue="Attrition", palette={'No': '#740001', 'Yes': '#eeba30'})
plt.title("Attrition by Department", fontsize=15)
plt.xlabel("Department")
plt.ylabel("Number of Employees")

for container in ax.containers:
    ax.bar_label(container, fmt='%d', fontsize=10)
plt.tight_layout()
plt.show()
Press enter or click to view image in full size

Bar chart: Attrition by Department
Attrition is most pronounced in Sales and HR, suggesting these departments may require targeted retention efforts.

Attrition and Job Satisfaction
plt.figure(figsize=(8,6))
sns.countplot(data=df, x="JobSatisfaction", hue="Attrition", palette={"No": "#2986cc", "Yes": "#d075f9"})
plt.title("Attrition by Job Satisfaction", fontsize=15)
plt.xlabel("Job Satisfaction Level")
plt.ylabel("Attrition")
plt.xticks([0, 1, 2, 3], ['1 (Low)', '2', '3', '4 (High)'])
plt.legend(title='Attrition Count', labels=['No', 'Yes'])
plt.show()
Press enter or click to view image in full size

As expected, employees with lower satisfaction levels have a higher tendency to leave the organization.

Employee Tenure Distribution
plt.figure(figsize=(10,8))
sns.histplot(data=df, x="YearsAtCompany", bins=20, edgecolor="black", color='brown', kde=True, alpha=0.4)
mean = np.mean(df["YearsAtCompany"])
plt.axvline(mean, color="red", linestyle="--", linewidth=2, label=f"Average Years at Company: {mean:.1f}")
plt.legend()
plt.title("Employee Tenure Distribution")
plt.xlabel("Tenure")
plt.ylabel("Number of Employees")
plt.show()
Press enter or click to view image in full size

The average employee tenure is about 7 years, showing that most employees leave early in their careers with the company.

Years Since Last Promotion
plt.figure(figsize=(8,6))
sns.violinplot(data=df, x="Attrition", y="YearsSinceLastPromotion", inner="box", palette={'No': '#ADD8E6', 'Yes': '#ff00db'})
plt.title("Years Since Last Promotion by Attrition Status", fontsize=16, pad=20)
plt.xlabel("Attrition Status")
plt.ylabel("Years Since Last Promotion")
plt.show()
Press enter or click to view image in full size

Employees who have gone many years without promotion are more likely to resign. Beyond 10 years, virtually no employees remain without being promoted — a clear sign that promotion stagnation drives attrition.

Summary of Insights from phase 2 (Exploratory Data Analysis (EDA)
Overall attrition rate: ~16% of employees.
Overtime: Employees working overtime are more likely to quit.
Job Roles: Highest attrition in Sales Executive and Laboratory Technician.
Income: Lower income strongly correlates with attrition.
Age: Younger employees (20–30) are more prone to leaving.
Distance: Longer commute increases attrition likelihood.
Promotion: Lack of promotion over years predicts turnover.
Phase 3: Data/Feature Preprocessing
After our exploratory analysis in Phase 2, we moved into data preprocessing. This is a very important stage where the dataset is cleaned, encoded, scaled, and structured for machine learning models.

Creating a Copy of the Original Dataset
We began by creating a copy of the original dataset to avoid altering the raw data.

model_df = df.copy()
️Dropping Irrelevant Columns
Certain columns such as EmployeeCount, EmployeeNumber, Over18, and StandardHours held no predictive value since they were constant for all employees. These were removed to simplify the model.

model_df = model_df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
Encoding the Target Variable
The target column Attrition was encoded into numerical form, where: “No” = 0
“Yes” = 1

model_df["Attrition"] = model_df["Attrition"].replace({"No": 0, "Yes": 1, 2:1, "Y":1, "N": 0})

print("Unique Attrition Values:" model_df[Attrition].unique())
output:


To show if the conversion was successful, we use the .head() to print the first five rows.

Press enter or click to view image in full size

Identifying and Encoding Categorical Features
We identified all categorical columns and applied appropriate encoding:

Binary columns (e.g., `Gender`, `OverTime`) were Label Encoded.
Multi-class columns with ≤ 6 unique values were One-Hot Encoded.
High-cardinality columns were Label Encoded using category codes.
categorical_cols = model_df.select_dtypes(include=["object"]).columns.tolist()
binary_cols = ["Gender", "OverTime"]
small_multi_threshold = 6
for col in categorical_cols:
    if col == "Attrition":
        continue
    unique_vals_count = model_df[col].nunique()
    if col in binary_cols or unique_vals_count == 2:
        mapping = {val: idx for idx, val in enumerate(model_df[col].unique())}
        model_df[col] = model_df[col].map(mapping)
    elif unique_vals_count <= small_multi_threshold:
        dummies = pd.get_dummies(model_df[col], prefix=col, drop_first=True)
        model_df = pd.concat([model_df, dummies], axis=1)
        model_df = model_df.drop(columns=[col])
    else:
        model_df[col] = model_df[col].astype("category").cat.codes
Press enter or click to view image in full size

Dataset showing encoded columns
Feature Correlation
To understand how features relate to one another and to the target variable, we plotted a heatmap of feature correlations.
This helped us identify highly correlated variables that might introduce redundancy or multicollinearity issues during modeling.

plt.figure(figsize=(55,30))
sns.heatmap(model_df.corr(), annot=True)
plt.show()
Press enter or click to view image in full size

Observation:
Strong correlations were found among variables related to employee hierarchy, such as JobLevel, MonthlyIncome, and TotalWorkingYears. Such relationships are expected in HR datasets and were noted for interpretation during modeling.

Feature Scaling
To bring all numerical values onto a similar range and improve model convergence, we applied standard scaling across numeric columns.

#Scaling numerical columns
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
num_cols = model_df.select_dtypes(include=["int64","float64"]).columns
model_df[num_cols] = scaler.fit_transform(model_df[num_cols])
Insight Summary
1. All categorical columns were featured encoded to numerical columns using the label encoder
2. Feature correlation showed all input features are unique hence no further feature removal due to repetition
3. All features were scaled using StandardScaler
4. We noticed inbalanced data in the target feature but decided to keep it without SMOTE so it retains its originality thereby maintaining its integrity in the micmiking of real world data and to avoid the introduction of noise into the dataset.

Train-Test Split
Finally, we split the dataset into training (80%) and testing (20%) sets.

from sklearn.model_selection import train_test_split
X = model_df.drop('Attrition', axis=1)
y = model_df['Attrition']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12, stratify=y)
To display our current data, we check X.head() y.value_counts(), andy.head().

Summary of Phase 3
In this phase, we:

Dropped redundant columns for cleaner modeling.
Encoded categorical and target features for ML compatibility.
Scaled numerical data for balanced training.
Visualized correlations to understand feature dependencies.
Prepared the final dataset for model training and evaluation.
At this stage, the dataset was fully machine-learning-ready, setting the foundation for Phase 4: Modeling & Evaluation.

Phase 4: Modeling and Evaluation Metrics
In this phase, we built and compared several machine learning models to predict employee attrition.
Our goal was to identify which model could best classify employees who are likely to leave (“Yes”) and those who will stay (“No”).

We trained and evaluated five models:

Logistic Regression
Support Vector Machine (SVM)
Decision Tree
XGBoost
Random Forest
Each model was tested using metrics such as Accuracy, Precision, Recall, F1-score, and ROC–AUC.

1. Model Training
Below is the code snippet used to train and test each model:

# Logistic Regression
log = LogisticRegression()
log.fit(X_train, y_train)
log_preds = log.predict(X_test)
print(accuracy_score(y_test, log_preds))
# Support Vector Machine
svm = SVC()
svm.fit(X_train, y_train)
svm_preds = svm.predict(X_test)
print(accuracy_score(y_test, svm_preds))
# Decision Tree
tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)
tree_preds = tree.predict(X_test)
print(accuracy_score(y_test, tree_preds))
# Random Forest
forest = RandomForestClassifier()
forest.fit(X_train, y_train)
forest_preds = forest.predict(X_test)
print(accuracy_score(y_test, forest_preds))
# XGBoost
xgb = XGBClassifier()
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)
print(accuracy_score(y_test, xgb_preds))
2. Model Performance (Before Tuning)
The models performed differently across metrics.
Here’s what we observed from the initial results:

Logistic Regression: 87% accuracy — best overall balance across classes.
SVM: Similar accuracy (87%) but struggled with recall for attrition (“Yes”).
Decision Tree: 79% accuracy — likely overfitted.
Random Forest: 85% accuracy — strong precision, weak recall.
XGBoost: 85% accuracy — balanced but slightly below Logistic Regression.
Hyperparameter Tuning
We used GridSearchCV to tune key parameters for our models, optimizing their performance.

# Example: Random Forest Hyperparameter Tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid_search.fit(X_train, y_train)
grid_search.best_params_
After tuning, model accuracies improved slightly:

Random Forest: +0.01
SVM: +0.01
XGBoost: +0.01
Decision Tree: +0.03
Logistic Regression: +0.01
The changes were small but confirmed that our models were well-optimized.

Press enter or click to view image in full size

Focus on F1-Score
While accuracy was high across all models, our team decided to focus on F1-score for fairer model comparison.

This was because our dataset was imbalanced — far more employees stayed (“No”) than left (“Yes”).
So, we needed a metric that considered both precision and recall, ensuring that the model didn’t just predict “No” all the time.

After tuning:

The Logistic Regression model achieved the highest F1-scores:
F1 (“No”): 0.93
F1 (“Yes”): 0.51
This balance made Logistic Regression our best-performing model.
Press enter or click to view image in full size

Feature Importance
From the Random Forest model, we analyzed the most important features influencing employee attrition:

Monthly Income
Age
OverTime
Daily Rate
Total Working Years
These factors had the most significant impact on whether employees stayed or left the company.

importances = forest.feature_importances_
features = X.columns
importance_df = pd.DataFrame({'feature':features, 'Importance': 'importances'})
importance_df.sort_values(by='Importance', ascending=False, inplace=True)

plt.figure(figsize=(10,6))
sns.barplot(x=importances, y=features, palette="viridis")
plt.title("Feature Importance (Random Forest)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
Press enter or click to view image in full size

Key Insights from this phase
Logistic Regression outperformed other models with strong accuracy and balanced F1-scores.
SVM and XGBoost were close contenders, showing robust precision but weaker recall for attrition cases.
Decision Tree showed signs of overfitting — a trade-off for simplicity.
Random Forest offered valuable interpretability through feature importance analysis.
The major limitation was class imbalance, which affected recall for “Yes” predictions.
Deployment
After identifying the best model, we deployed our Logistic Regression model using Streamlit for real-time predictions.
The app allows HR managers to input employee data (like income, overtime, and years of experience) and instantly predict attrition risk.

Link to access application: https://employee-attrition-by-team-sentinel.streamlit.app

Screenshot of app:

Press enter or click to view image in full size

App Deployed on Streamlit
Press enter or click to view image in full size

Continuation of app deployed
Conclusion
Employee attrition remains one of the most pressing challenges for organizations today. Through this project, our team demonstrated how data-driven insights and machine learning can play a key role in identifying employees who are most at risk of leaving. This predictive model will help organizations manage employee retention effectively.

You can access the complete project and codebase on Github

Team Members:
Michael Nzere, Victor Ola, Temitope Samuel Akintoye, Mariam Osunkunle, Lum Precious, Nneoma Anne Ezealuma, Benson Aworunse Michael, Rowland Obiosah, Ntube Lenna, Usman Destiny, Andrew Alfred.

Supervised by: 
Ukpoweh Gift
