# E-commerce Sales Analytics & Delivery Time Prediction

## 📌 Project Overview

This project focuses on analyzing e-commerce sales data and developing a Machine Learning regression model to predict delivery time in days.

It combines Exploratory Data Analysis (EDA), statistical analysis, data preprocessing, feature engineering, and predictive modeling using Python and Scikit-learn.

The project explores revenue patterns across different product categories and regions while developing a Decision Tree Regression model to predict delivery days based on order-related features.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis on e-commerce sales data.
- Analyze revenue distribution across product categories and regions.
- Perform statistical analysis and identify potential revenue outliers.
- Examine relationships between numerical features.
- Extract useful features from order dates.
- Prepare categorical and numerical variables for Machine Learning.
- Build a Decision Tree Regression model.
- Predict delivery days using order-related features.
- Evaluate model performance using regression metrics.
- Compare different Decision Tree depths using Cross-Validation.

## 📊 Dataset Information

- Total Records: 5,000
- Total Columns: 12
- Domain: E-commerce

### Dataset Features

- Order ID
- Order Date
- Customer ID
- Product Category
- Region
- Quantity
- Unit Price
- Discount
- Payment Method
- Delivery Days
- Customer Rating
- Revenue

## 🛠️ Technologies & Libraries Used

**Programming Language**
- Python

**Data Manipulation**
- Pandas
- NumPy

**Machine Learning**
- Scikit-learn
- Decision Tree Regressor

**Data Preprocessing**
- OneHotEncoder
- ColumnTransformer

**Model Selection & Validation**
- train_test_split
- cross_val_score

**Model Evaluation**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## 🔍 Project Workflow

### 1. Data Loading & Inspection

- Load the e-commerce dataset using Pandas.
- Inspect dataset dimensions and data types.
- Check missing values and duplicate records.
- Examine descriptive statistics and unique values.
- Identify categorical and numerical columns.

### 2. Exploratory Data Analysis (EDA)

- Analyze product categories and regions.
- Examine customer rating distributions.
- Analyze revenue by product category and region.
- Perform revenue aggregation using SUM, MAX, and MIN.
- Examine quantity, unit price, discount, and delivery days.
- Explore correlations between selected numerical features.

### 3. Statistical Analysis & Outlier Detection

- Calculate Q1, Q2, and Q3.
- Calculate the Interquartile Range (IQR).
- Determine upper and lower outlier boundaries.
- Identify potential revenue outliers using the IQR method.
- Examine revenue distributions and statistical summaries.

### 4. Feature Engineering

- Convert order_date into datetime format.
- Extract order_year.
- Extract order_month.
- Extract order_dayofweek.
- Remove the original order_date column after feature extraction.

### 5. Data Preprocessing

- Separate input features (X) and target variable (y).
- Split data into training and testing sets.
- Apply One-Hot Encoding to categorical features.
- Use ColumnTransformer for feature transformation.
- Pass remaining numerical features through the transformer.

### 6. Machine Learning Model Development

**Algorithm: Decision Tree Regression**

- Train a Decision Tree Regressor.
- Generate delivery time predictions.
- Compare predicted values with actual values.
- Experiment with different Decision Tree configurations.

### 7. Cross-Validation & Hyperparameter Experiments

- Apply 5-Fold Cross-Validation.
- Experiment with different maximum tree depths:
  - 3
  - 5
  - 7
  - 10
  - 15
- Compare cross-validation R² scores.
- Train a final Decision Tree model with max_depth=3.

### 8. Model Evaluation

Evaluate the final model using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Also compare training and testing R² scores to examine model performance.

## 🤖 Machine Learning Details

**Algorithm:** Decision Tree Regressor

**Prediction Target:** delivery_days

**Train-Test Split:**
- Training Data: 80%
- Testing Data: 20%
- Random State: 42

**Categorical Features:**
- product_category
- region
- payment_method

**Input Features:**
- product_category
- region
- quantity
- unit_price
- discount
- payment_method
- order_year
- order_month
- order_dayofweek

**Final Model Configuration:**
- Algorithm: DecisionTreeRegressor
- Maximum Tree Depth: 3
- Random State: 42

## 📈 Evaluation Metrics

**MAE (Mean Absolute Error)**

Measures the average absolute difference between actual and predicted delivery days.

**RMSE (Root Mean Squared Error)**

Measures prediction errors while giving greater weight to larger errors.

**R² Score**

Measures how well the model explains the variation in delivery days.

Actual evaluation scores will be documented after verifying the model output.

## 🎓 Key Learning Outcomes

Through this project, I gained practical experience in:

- Exploratory Data Analysis
- Statistical Analysis
- Outlier Detection using IQR
- Feature Engineering
- Categorical Data Encoding
- Decision Tree Regression
- Cross-Validation
- Hyperparameter Experiments
- Regression Model Evaluation
- Predictive Modeling

## 📂 Project Structure

E-commerce-sales-analytics/
- mainEcomsales.py
- README.md
- .gitignore

## 🚀 Project Goal

To apply Data Science and Machine Learning techniques to e-commerce data, discover meaningful revenue patterns, and develop a predictive model for estimating delivery time in days.

---

**Author:** Faraz

**Focus:** Data Science | Machine Learning | Predictive Modeling
