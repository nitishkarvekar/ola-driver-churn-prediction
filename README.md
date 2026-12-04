# Ola Driver Churn Prediction & Retention Analysis

## Project Overview
This project presents an Exploratory Data Analysis (EDA), feature engineering pipeline, and machine learning classification study of driver attrition at Ola. Using a longitudinal monthly panel dataset (`ola_driver.csv`) of **19,104 monthly records** aggregated into **2,381 unique driver profiles** (`2019–2020`), the analysis investigates how quarterly performance ratings, income stability, business generation, tenure, and city demographics influence driver churn, comparing **Random Forest** and **Gradient Boosting** models with threshold optimization (`0.35`) to prioritize high-recall retention interventions.

---

## Business Problem & Objectives
Driver churn creates severe operational disruptions, high onboarding and acquisition costs, and reduced rider fulfillment. Management needs an analytical framework to identify key churn drivers and score at-risk drivers before departure:
1. **Performance & Rating Dynamics:** How strongly do quarterly performance ratings and rating improvements/drops correlate with driver attrition and subsequent business value?
2. **Compensation & Earnings Stability:** Do lower average monthly earnings, stagnant income, or negative business volume differentiate leavers from retained drivers?
3. **Tenure, Demographics & Geography:** How do driver tenure, age, education, grade, and city tiers (`C1`–`C29`) influence attrition risk?
4. **Predictive Modeling & Threshold Optimization:** Can tree-based ensemble models accurately classify churn risk, and what probability threshold maximizes recall without overwhelming retention budgets?

---

## Dataset Summary
* **Source File:** `ola_driver.csv`
* **Raw Panel Records:** 19,104 monthly observations across 13 columns (`2019-01-01` to `2020-12-01`)
* **Engineered Driver-Level Dataset:** 2,381 unique drivers across 41 features (`Target = 1` if `LastWorkingDate` is present)
* **Data Integrity:** 0 duplicate rows or duplicate `(Driver_ID, MMM-YY)` pairs; minor missingness in `Age` ($0.32\%$) and `Gender` ($0.27\%$) imputed with median/mode, and `LastWorkingDate` ($91.54\%$ null) encoded into the binary churn target
* **Key Distributions:**
  * **Overall Attrition Rate:** $67.87\%$ Left ($1,616$ drivers) vs. $32.13\%$ Retained ($765$ drivers)
  * **Age:** Mean $34.67$ years | Median $34.00$ years (Range: $21$–$58$)
  * **Monthly Income:** Mean $65,652.03$ | Median $60,087.00$ (Range: $10,747$–$188,418$)
  * **Monthly Business Value:** Mean $571,662.07$ | Median $250,000.00$ (Skewness: $6.97$, reflecting high-performing top earners and clawbacks/adjustments)
  * **Quarterly Rating:** Observed values range from `1` to `4` ($0.00\%$ of records achieved rating `5`)

---

## Key Findings & Statistical Insights

### 1. Quarterly Rating & Performance Trajectory
* **Strongest Churn Signal:** `Quarterly_Rating` exhibits the strongest negative correlation with churn ($r = -0.51$), followed by `Rating_Increase_Count` ($r = -0.43$). Drivers who improve their rating over time are substantially more likely to stay.
* **Post-Drop Business Contraction:** Following a quarterly rating drop, drivers generate **$297,364.31$ less** in mean subsequent business value compared to peers without a rating drop, highlighting performance drops as an early warning signal.

### 2. Income & Business Value Gaps
* **Earnings Disparity:** Leavers earn **$11,995.42$ less** in mean monthly income ($-12,002.00$ median gap) than retained drivers.
* **Business Output Gap:** Leavers generate **$7,416,880.55$ less** in mean cumulative business value ($-2,171,185.00$ median gap) than stayers, reflecting both lower monthly productivity and shorter active tenure.

### 3. Demographics, Tenure & Regional Patterns
* **Tenure & Age:** Leavers have a shorter mean tenure by **$7.48$ months** ($-1.41$ months median) and are slightly younger on average ($-1.01$ years mean gap). Age shows a weak positive correlation with quarterly rating ($r = 0.1718$).
* **City & Seasonal Trends:** Attrition varies noticeably across cities (all 29 cities have $\ge 30$ drivers), with `C13` recording the highest attrition rate ($81.69\%$ across $71$ drivers) and `C18` leading 12-month rating improvement ($0.25$). Average quarterly ratings peak in **March** ($2.09$) and dip in **January** ($1.95$).

### 4. Predictive Modeling & Operating Threshold (`0.35`)
* **Model Comparison:** Both tuned ensemble models performed strongly on the stratified hold-out test set:
  * **Gradient Boosting (`n_estimators=150`, `max_depth=2`, `learning_rate=0.05`):** CV ROC-AUC `0.8688` | Test ROC-AUC **`0.9041`** | Average Precision `0.9433`
  * **Random Forest (`n_estimators=100`, `max_depth=8`, `max_features='sqrt'`):** CV ROC-AUC `0.8751` | Test ROC-AUC **`0.8990`** | Average Precision `0.9447`
* **Threshold Optimization:** Lowering the classification threshold from `0.50` to **`0.35`** boosts test **Recall from $91.67\%$ to $95.99\%$** and **F1-Score to $0.9001$** (at $84.74\%$ precision), minimizing missed leavers. Within the top $10\%$ highest-risk scored cohort ($238$ drivers), the historical attrition rate is **$100.00\%$**, capturing **$14.73\%$** of all observed leavers.

---

## Actionable Business Recommendations
* **Early-Warning Rating Interventions:** Trigger proactive coaching, route optimization, and incentive check-ins whenever a driver's `Quarterly_Rating` stagnates at `1`–`2` or drops quarter-over-quarter, preventing the $-297.4\text{K}$ business contraction and subsequent exit.
* **Tiered Retention Outreach via Risk Scoring:** Deploy the tuned ensemble model monthly using the **`0.35` operating threshold** to flag at-risk drivers. Prioritize high-touch retention offers (earnings guarantees, fuel/maintenance bonuses) for the **top $10\%$ risk tier** while using automated nudges for moderate-risk drivers.
* **Targeted City & Onboarding Support:** Concentrate regional operations reviews in high-attrition hubs such as `C13` ($81.69\%$ churn) and strengthen early-tenure onboarding during the first $6$–$12$ months, alongside Q1 seasonal engagement programs to counter the January rating dip ($1.95$).
* **Methodological Note:** Because `Target` is derived retrospectively from `LastWorkingDate`, all relationships represent observational associations rather than causal effects and should be validated via controlled A/B retention pilots.

---

## Repository Structure
```text
├── ola_driver.csv                      # Raw longitudinal monthly panel dataset (19,104 records)
├── ola_driver_churn_prediction.ipynb   # Main Jupyter Notebook with EDA, feature engineering & ML models
├── ola_driver_churn_report.pdf         # Exported PDF report of the complete analysis & findings
└── README.md                           # Project documentation, methodology & summary of insights
```

---

## Technologies & Libraries Used
* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning & Evaluation:** `scikit-learn` (`RandomForestClassifier`, `GradientBoostingClassifier`, `GridSearchCV`, `StratifiedKFold`, ROC-AUC, Precision-Recall & Threshold Analysis)
