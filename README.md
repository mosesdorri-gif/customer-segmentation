# Credit Card Customer Segmentation and Risk Scoring

An unsupervised learning project that segments credit card customers by behavior, profiles each segment, and builds a transparent customer-level risk index. The goal is to turn clusters into business decisions (targeting, risk monitoring, retention) rather than stopping at cluster labels.

## Business Question

Which behavioral groups exist in a credit card portfolio, how risky is each one, and what action fits each group?

## Dataset

- **Source:** Credit card customer dataset (`CC GENERAL.csv`, commonly distributed on Kaggle)
- **Size:** about 9,000 customers; 8,949 after cleaning
- **Period:** a 6-month behavioral snapshot, anonymized
- **Contents:** balance, purchases, cash advances, credit limit, payments, minimum payments, purchase and payment frequencies, and percentage of full payments
- **Limitation:** there are no default or churn labels, so "risk" in this project is inferred from behavior and is not validated against real outcomes

## Approach

### 1. Cleaning
- Flag missing `MINIMUM_PAYMENTS` with an indicator column, then impute with the median (a missing value often means no payment was due)
- Drop rows with a missing or zero `CREDIT_LIMIT`

### 2. Feature engineering (done before clustering)
Ratio features that capture behavior independent of account size:

| Feature | Definition |
|---|---|
| `CREDIT_UTILIZATION` | balance / credit limit |
| `PAYMENT_TO_BALANCE` | payments / (balance + 1) |
| `PURCHASE_TO_LIMIT` | purchases / credit limit |
| `PAYMENT_TO_PURCHASE` | payments / (purchases + 1) |
| `AVAILABLE_CREDIT` | credit limit - balance (floored at 0) |
| `CASH_ADVANCE_SHARE` | cash advance / (cash advance + purchases + 1) |
| `MIN_PAY_RATIO` | minimum payments / (payments + 1) |

Smoothed denominators (+1) avoid infinite or missing values without dropping customers. Ratios are capped at the 99th percentile to limit the effect of extreme outliers.

### 3. Preprocessing
- `log1p` transform on heavily right-skewed columns (skew > 1)
- Standardization with `StandardScaler`

### 4. Choosing the number of clusters
K is chosen using several criteria rather than the elbow alone:
- Inertia (elbow)
- Silhouette score
- Davies-Bouldin index
- Calinski-Harabasz index
- Bootstrap stability (adjusted Rand index across resampled runs)

### 5. Models compared
- **KMeans** (final segmentation, K = 4)
- **Gaussian Mixture Model** (soft assignments, model selection by BIC)
- **HDBSCAN** (density-based, run on a 10-component PCA projection to find atypical accounts)

### 6. Risk index
A customer-level score built from five signals, each oriented so that higher means riskier:

| Signal | Source |
|---|---|
| Utilization | `CREDIT_UTILIZATION` |
| Low repayment | inverse of `log1p(PAYMENT_TO_BALANCE)` |
| Cash advance reliance | `CASH_ADVANCE_SHARE` |
| Minimum payment burden | `log1p(MIN_PAY_RATIO)` |
| No full payment | inverse of `PRC_FULL_PAYMENT` |

Each signal is z-scored and combined with explicit weights (0.30 / 0.25 / 0.15 / 0.15 / 0.15). The weights are assumptions, so their effect is tested with a sensitivity analysis: 500 random weight vectors are drawn from a Dirichlet distribution and the cluster ranking is compared to the baseline using Spearman correlation.

### 7. Explaining the segments
An XGBoost classifier is trained to predict segment membership from the features, and SHAP values show which features define each segment. This explains the clustering and is not a default-prediction model.

## Results

### Segments (KMeans, K = 4, cluster medians)

| Cluster | Size | Persona | Key behavior | Risk |
|---|---|---|---|---|
| 0 | 34.5% | **Active revolvers** | Purchase frequency 0.83, ~54% utilization, repays ~63% of balance, never pays in full | Medium |
| 1 | 29.1% | **Cash-advance dependents** | No purchases, 100% cash advance share, highest utilization (~62%), lowest repayment (~39%) | High |
| 2 | 33.6% | **Transactors** | ~2% utilization, regular spending, highest full-payment rate (~27%) | Low |
| 3 | 2.8% | **Dormant** | Purchase frequency ~0.12, $0 payments, small balance | Low, churn risk |

Median credit limits are similar across segments ($3,000 to $3,700), so behavior rather than credit-line size separates customers.

### Recommended actions
- **Active revolvers:** balance-transfer or installment offers; monitor for drift toward cash-advance use
- **Cash-advance dependents:** early-warning outreach, hardship options, tighter limit management
- **Transactors:** rewards and limit increases to grow spend at low risk
- **Dormant:** reactivation campaign; review for closure if inactive

### Density-based check (HDBSCAN)

| Label | Customers | Share |
|---|---|---|
| Noise (-1) | 22 | 0.2% |
| 0 | 237 | 2.6% |
| 1 | 8,628 | 96.4% |
| 2 | 62 | 0.7% |

HDBSCAN places 96% of customers in a single cluster, which indicates that behavior varies along a continuum rather than forming well-separated groups. The KMeans segments should therefore be read as a practical partition for targeting. HDBSCAN is most useful for flagging a small group of roughly 300 atypical accounts for separate review.

### Risk index results (initial version)

| Cluster | Persona | Mean risk score |
|---|---|---|
| 3 | Dormant | 0.882 |
| 1 | Cash-advance dependents | 0.547 |
| 0 | Active revolvers | 0.280 |
| 2 | Transactors | -0.834 |

Transactors are clearly the safest segment. The Dormant segment ranked riskiest, which is an artifact of the score: customers with $0 in payments are penalized by three repayment-based signals even though they owe almost nothing. The cluster score distributions for Dormant and Cash-advance dependents also overlap substantially, so the ordering between them is not clean.

**Fix:** the repayment-based signals (low repayment, minimum payment burden, no full payment) are scaled by an exposure factor based on utilization, so inactivity is no longer treated as risky. The adjusted score and its sensitivity analysis are the version to report.

## Limitations

- Risk is inferred from behavior; there are no default or churn labels to validate against
- The data is a 6-month, anonymized snapshot of about 9,000 customers, so segments may shift with seasonality
- Risk index weights are assumptions, not learned from data
- Cluster boundaries are not sharply defined (see the HDBSCAN result), so segment membership is soft for many customers

## Repository Structure

```
.
├── README.md
├── customer_segmentation.ipynb   # full analysis notebook
└── data/
    └── CC GENERAL.csv            # not included; download separately
```

## How to Run

1. Open `customer_segmentation.ipynb` in Google Colab (or Jupyter).
2. Place `CC GENERAL.csv` where the loading cell expects it, or update the path in the first cell.
3. Run the cells in order.

**Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn (1.3 or newer for HDBSCAN), scipy, xgboost, shap

## Possible Extensions

- Validate the risk index against real delinquency or churn labels if available
- Reimplement the feature pipeline in SQL or PySpark to show scalability
- Simulate an A/B test of a segment-targeted offer (uplift, power, and sample size)
- Package the pipeline with a scoring function and a small Streamlit or FastAPI demo
- Check segments for fairness against sensitive attributes before any real deployment
