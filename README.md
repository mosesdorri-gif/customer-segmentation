# Credit Card Customer Segmentation & Behavioral Scoring

## Overview

This project develops an unsupervised machine learning pipeline to segment credit card customers based on their transactional activity, spending behaviour, payment patterns, and credit utilization.

Using the **CC GENERAL** dataset, the project engineers domain-specific financial features and applies Principal Component Analysis (PCA) and K-Means clustering to identify distinct customer behavioural segments.

The project combines:

**Financial Feature Engineering → Standardization → PCA → V-Score → K-Means Clustering → Customer Segmentation**

---

## Objectives

- Analyze credit card customer behaviour using transactional data
- Engineer financial ratios that capture spending, repayment, and credit utilization
- Reduce correlated behavioural variables using PCA
- Construct a composite behavioural V-Score
- Identify distinct customer segments using K-Means clustering
- Determine an appropriate number of clusters using the Elbow Method
- Profile and interpret the resulting customer segments
- Explore potential applications of customer segmentation in financial services

---

## Dataset

The **CC GENERAL** dataset contains information on approximately 9,000 credit card customers and their purchasing, payment, cash advance, and credit utilization behaviour.

Key variables include:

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

The dataset does not contain a predefined customer-segment label, making it suitable for unsupervised learning.

---

# Methodology

## 1. Data Preparation

The dataset was inspected for:

- Missing values
- Duplicate observations
- Invalid values
- Outliers
- Highly skewed financial variables

The dataset was prepared for downstream dimensionality reduction and clustering.

---

## 2. Financial Feature Engineering

Domain-specific financial ratios were created to capture relationships between customer spending, repayment, balances, and available credit.

### Payment-to-Balance Ratio

```text
PAYMENT_TO_BALANCE = PAYMENTS / BALANCE
