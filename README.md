# Credit Card Customer Segmentation & Behavioral Scoring

## Overview

This project develops an unsupervised machine learning pipeline to segment credit card customers based on their transactional activity, spending behaviour, payment patterns, and credit utilization.

Using the **CC GENERAL** dataset, the project engineers domain-specific financial features and applies **Principal Component Analysis (PCA)** and **K-Means clustering** to identify distinct customer behavioural segments.

### Pipeline

**Financial Feature Engineering → Standardization → PCA → V-Score → K-Means Clustering → Customer Segmentation**

---

## Objectives

- Analyze credit card customer behaviour using transactional data
- Engineer financial ratios capturing spending, repayment, and credit utilization
- Reduce correlated behavioural variables using PCA
- Construct a composite behavioural V-Score
- Identify distinct customer segments using K-Means clustering
- Determine the optimal number of clusters using the Elbow Method
- Profile and interpret the resulting customer segments
- Explore potential applications of customer segmentation in financial services

---

## Dataset

The **CC GENERAL** dataset contains approximately 9,000 credit card customers and information regarding purchasing, payment, cash advance, and credit utilization behaviour.

### Key Variables

- `BALANCE`
- `BALANCE_FREQUENCY`
- `PURCHASES`
- `ONEOFF_PURCHASES`
- `INSTALLMENTS_PURCHASES`
- `CASH_ADVANCE`
- `PURCHASES_FREQUENCY`
- `ONEOFF_PURCHASES_FREQUENCY`
- `PURCHASES_INSTALLMENTS_FREQUENCY`
- `CASH_ADVANCE_FREQUENCY`
- `CASH_ADVANCE_TRX`
- `PURCHASES_TRX`
- `CREDIT_LIMIT`
- `PAYMENTS`
- `MINIMUM_PAYMENTS`
- `PRC_FULL_PAYMENT`
- `TENURE`

The dataset does not contain predefined customer-segment labels, making it suitable for unsupervised learning.

---

## Methodology

### 1. Data Preparation

The dataset was examined and prepared for analysis by investigating:

- Missing values
- Duplicate observations
- Invalid values
- Outliers
- Highly skewed financial variables

---

### 2. Financial Feature Engineering

Domain-specific financial features were engineered to capture relationships between spending, repayment, balances, and available credit.

#### Payment-to-Balance Ratio

`PAYMENT_TO_BALANCE = PAYMENTS / BALANCE`

Measures payment activity relative to the customer's outstanding balance.

#### Purchase-to-Limit Ratio

`PURCHASE_TO_LIMIT = PURCHASES / CREDIT_LIMIT`

Measures purchase activity relative to the customer's credit limit and provides an indication of credit utilization.

#### Payment-to-Purchase Ratio

`PAYMENT_TO_PURCHASE = PAYMENTS / PURCHASES`

Measures payment activity relative to purchase activity.

#### Available Credit

`AVAILABLE_CREDIT = CREDIT_LIMIT - BALANCE`

Represents the customer's unused credit capacity.

#### Balance-to-Purchase Ratio

`BALANCE_TO_PURCHASE = BALANCE / PURCHASES`

Measures the relationship between outstanding balance and purchase activity.

These engineered features were designed to capture behavioural relationships that may not be apparent from the original variables alone.

---

### 3. Feature Standardization

The engineered financial features were standardized before applying PCA and K-Means.

Standardization ensures that variables with different numerical scales do not disproportionately influence the clustering algorithm.

---

### 4. Principal Component Analysis

**Principal Component Analysis (PCA)** was applied to the standardized behavioural features.

PCA was used to:

- Reduce dimensionality
- Address correlations between engineered variables
- Identify dominant behavioural patterns
- Create a lower-dimensional representation of customer behaviour

The first principal component captured the dominant direction of variation across the engineered financial features.

This component was used to construct the **V-Score**.

---

### 5. V-Score

The **V-Score** is a composite behavioural score derived from the first principal component.

It summarizes the dominant dimension of variation across the engineered financial features into a single score.

This allows customers to be compared along a common behavioural dimension while reducing redundancy among correlated variables.

The V-Score was also used to assist with the interpretation and profiling of customer clusters.

---

### 6. K-Means Clustering

**K-Means clustering** was used to identify groups of customers with similar financial behaviour.

The algorithm assigns customers to clusters by minimizing within-cluster variation.

Because the dataset does not provide predefined customer-segment labels, the clusters were discovered from the underlying behavioural patterns in the data.

---

### 7. Selecting the Number of Clusters

The **Elbow Method** was used to evaluate different values of K.

Cluster inertia was examined as the number of clusters increased.

The selected number of clusters represents a balance between:

- Within-cluster compactness
- Model simplicity
- Interpretability

---

### 8. Cluster Profiling

After clustering, each segment was analyzed using behavioural statistics including:

- Median V-Score
- Balance
- Purchase activity
- Payment activity
- Credit limit
- Credit utilization
- Cash advance activity

These statistics were used to translate the numerical clusters into interpretable customer behavioural profiles.

---

## Results

The K-Means analysis identified distinct groups of credit card customers exhibiting different patterns of:

- Spending behaviour
- Repayment activity
- Credit utilization
- Outstanding balances
- Cash advance usage

The PCA-derived V-Score provided a simplified behavioural dimension that assisted in comparing and interpreting the customer segments.

The resulting clusters demonstrate how unsupervised machine learning can uncover meaningful behavioural patterns without requiring predefined customer labels.

Feature importance was examined to understand which variables contributed most strongly to the model's predictions.

The most influential features were:

| Feature | Importance |
|---|---:|
| `risk_score` | 0.755 |
| `balance` | 0.096 |
| `monthly_ir` | 0.062 |
| `tenure_ye` | 0.029 |
| `customer_segment_Mass` | 0.017 |

The model placed the greatest importance on `risk_score`, which accounted for approximately **75.5% of the model's total feature importance**. `balance`, `monthly_ir`, and `tenure_ye` were the next most influential variables.

These results provide insight into which behavioural and financial variables the model relied on most heavily when making predictions.

Feature importance is used for **model interpretation rather than causal inference**; a high feature importance indicates that a variable was useful to the model but does not imply that the variable directly causes the predicted outcome.

### Key Observation

The strong contribution of `risk_score` suggests that the model's predictions are heavily driven by the underlying behavioural information captured by this variable. Further analysis using SHAP can be used to investigate how individual features influence predictions and whether higher or lower feature values push predictions toward different outcomes.


---

## Potential Applications

The resulting customer segments could potentially support financial-service applications such as:

### Customer Relationship Management

Identifying groups of customers with similar spending and payment behaviours.

### Targeted Marketing

Developing targeted offers based on customer behavioural profiles.

### Customer Retention

Identifying behavioural segments that may require different retention strategies.

### Credit Risk Analysis

Using behavioural segments as an additional input for downstream risk analysis.

### Product Personalization

Developing financial products or services targeted toward specific customer profiles.

> **Note:** The clusters identified in this project should not be interpreted as formal credit-risk classifications. Additional modelling, validation, and domain expertise would be required before using customer segments for real-world credit decisions.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- K-Means Clustering
- Principal Component Analysis (PCA)

---

## Project Workflow

CC GENERAL Dataset  
↓  
Data Cleaning & Preparation  
↓  
Financial Feature Engineering  
↓  
Feature Standardization  
↓  
Principal Component Analysis  
↓  
V-Score Construction  
↓  
Elbow Method  
↓  
K-Means Clustering  
↓  
Cluster Profiling  
↓  
Customer Behavioral Segmentation

---

## Key Takeaways

This project demonstrates an end-to-end unsupervised machine learning workflow applied to credit card customer data.

The analysis combines:

- Domain-specific financial feature engineering
- Dimensionality reduction
- Composite behavioural scoring
- Unsupervised clustering
- Cluster evaluation
- Business interpretation

The project demonstrates how transactional and credit-card account data can be transformed into interpretable behavioural segments using statistical and machine learning techniques.

---


## Disclaimer

This project is intended for educational and portfolio purposes.

The customer segments and V-Score should not be interpreted as validated credit-risk classifications or used for real-world lending decisions without additional statistical validation, regulatory review, and domain expertise.
