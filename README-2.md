# Vehicle Safety Recall Risk Capstone

## Overview

This capstone explores whether early consumer complaint patterns can provide useful warning signals for later vehicle safety recalls. The project uses public data from the National Highway Traffic Safety Administration (NHTSA) Office of Defects Investigation (ODI) and builds an interpretable Logistic Regression baseline model.

The earlier capstone proposal focused on predicting warranty repairs and early vehicle failures from manufacturer sales and service records. Because those proprietary records are not publicly available, the project was refined rather than using synthetic data. The revised project keeps the same proactive-risk goal while using real NHTSA complaint and recall data.

## Research Question

**Among vehicle make-model-year combinations that receive at least one NHTSA consumer complaint during an early two-year observation window, can early complaint patterns and prior recall history help predict whether that vehicle combination will receive a new NHTSA safety recall during the following two years?**

## Notebook

The complete exploratory data analysis, cleaning, feature engineering, modeling, visualizations, and evaluation are contained in:

**[Capstone_EDA.ipynb](Capstone_EDA.ipynb)**

## Data

The underlying datasets come from the **National Highway Traffic Safety Administration (NHTSA)**:

- NHTSA Datasets and APIs: https://www.nhtsa.gov/nhtsa-datasets-and-apis
- NHTSA complaint flat-file documentation: https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt

For reproducible CSV loading, the notebook uses yearly snapshots from the public `flotwig/nhtsa-data` repository, which states that its datasets are collected from NHTSA APIs. The mirror is not operated or endorsed by NHTSA:

- https://github.com/flotwig/nhtsa-data

The submitted results use the data snapshot available on **August 15, 2026**. The source files are updated over time, so exact counts may change slightly if the notebook is rerun later.

### Data Scope

The analysis uses model years **2020, 2021, and 2022**.

- Raw complaint records: **79,583**
- Raw recall records: **5,917**
- Complaints retained in the early feature windows: **23,234**
- Final make-model-year observations: **1,493**
- Groups with a future recall in the target window: **503 (33.7%)**

The feature window covers January 1 of the model year through December 31 of the following year. The target window is the next two complete calendar years. This design separates predictor information from future recall outcomes.

## Data Cleaning and Feature Engineering

The notebook checks missing values and duplicates, parses complaint and recall dates, normalizes make/model strings for joins, filters records to the defined time windows, and examines complaint-count outliers.

The major engineered features include:

- Total early complaint count
- First-year versus second-year complaint activity
- Complaint growth
- Crash, fire, and severe-outcome rates
- Number of unique complaint component categories
- Distribution of complaints across major component categories
- Time to first complaint
- Complaint activity span
- Number of recalls already known by the end of the feature window

Complaint counts contain legitimate high-volume outliers. Instead of deleting those observations, the analysis retains them and uses logarithmic transformations for heavily skewed count features.

## Exploratory Findings

Complaint activity is highly right-skewed: most make-model-year groups have relatively few complaints, while a smaller set has substantially higher volumes. Groups that later receive a recall generally show higher complaint activity, but complaint count alone does not determine recall status.

The complaint data span multiple component categories, with electrical systems, power train, steering, service brakes, forward collision avoidance, engines, visibility, and related categories appearing frequently. These component patterns are converted into group-level proportions for modeling.

## Baseline Model

The baseline model is **Logistic Regression** using a scikit-learn preprocessing pipeline.

To provide a more realistic evaluation, the project uses a time-based split:

- **Training:** model years 2020 and 2021 — 952 observations
- **Testing:** model year 2022 — 541 observations

The primary evaluation metric is **ROC-AUC** because the positive future-recall class represents roughly one-third of the analytical sample and the project is interested in ranking higher-risk vehicle groups across possible decision thresholds.

### Results

| Metric | Score |
|---|---:|
| 5-fold training CV ROC-AUC | **0.778 ± 0.015** |
| 2022 test ROC-AUC | **0.774** |
| Average Precision | **0.615** |
| Accuracy | **0.747** |
| Precision | **0.612** |
| Recall | **0.544** |
| F1 Score | **0.576** |
| Majority-class accuracy | **0.684** |

The baseline therefore performs better than a simple majority-class accuracy benchmark and provides meaningful ranking ability on a later model-year holdout.

Permutation importance indicates that **prior recall history**, **diversity of early complaint components**, and **manufacturer/make** provide the largest contributions to test-set ROC-AUC. These are predictive associations within this sample and should not be interpreted as causal evidence or as manufacturer safety rankings.

## Conclusion

The initial analysis supports continuing the revised capstone direction. Early NHTSA complaint patterns and prior recall history contain measurable signal about whether a make-model-year combination will receive a subsequent safety recall. The Logistic Regression baseline reaches a time-based test ROC-AUC of approximately **0.77**, providing a solid benchmark for comparison with additional models in later modules.

## Limitations

- NHTSA consumer complaints are not manufacturer warranty claims, so this analysis does not directly estimate warranty repair probability or repair cost.
- Only vehicle groups with at least one complaint during the feature window enter the analytical dataset.
- Sales volume and vehicles-in-operation are unavailable, so complaint counts are not normalized by market exposure.
- Text-based make/model normalization may not resolve every naming mismatch between complaints and recalls.
- A recall is a regulatory safety outcome, not a direct measure of warranty severity or repair cost.
- Logistic Regression is intentionally used as the initial baseline; later work can compare additional algorithms and improve feature construction.

## Repository Structure

```text
.
├── README.md
└── Capstone_EDA.ipynb
```

No raw data files need to be committed because the notebook can load the public CSV sources directly. If local copies are placed in `data/raw/`, the notebook will use those files instead.

## Tools Used

- Python
- pandas / NumPy
- Matplotlib / seaborn
- scikit-learn
- Jupyter Notebook
