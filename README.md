# Predicting Student Grade Classes at Lipa City National High School

Predicting a junior high school student's **general-average tier** from demographic information, study habits, and support factors, using classical machine learning (scikit-learn).

This repository accompanies the IEEE-format paper *"Predicting Student Grade Classes at Lipa City National High School using Demographic, Study Habit and Support Factors"* (see `IEEE Paper.pdf`).

---

## 1. Overview

Early identification of students who are likely to struggle academically allows teachers and advisers to step in sooner. This project builds a **multi-class classifier** that predicts which of five grade tiers a student belongs to, based on a short survey they answered.

- **Task:** Multi-class classification (5 ordered classes)
- **Data:** Paper survey of **1,000 students** (Grades 7-10), collected in November 2026. The general average is **self-reported**.
- **Methodology:** Follows the ten stages of the Machine Learning Life Cycle.
- **Intended use:** An **advisory tool** that flags students who may need support. It is **not** an automated grading mechanism.

### Target classes (grade tiers)

| Tier | General average | Meaning |
|---|---|---|
| `Below 75` | below 75% | Did not meet expectations |
| `75-79` | 75-79% | Fairly satisfactory / passing |
| `80-84` | 80-84% | Satisfactory / average |
| `85-89` | 85-89% | Very satisfactory / high |
| `90+` | 90% and above | Outstanding |

---

## 2. Repository contents

| File | Description |
|---|---|
| `student_performance_analysis.ipynb` | Main notebook: full pipeline from data loading to model export |
| `student analysis.ipynb` | Variant of the notebook; the only difference is how Figures 2 and 5 are drawn (boxplot and KDE plot instead of stacked bars and count plot) |
| `student_survey_data.csv` | Raw survey data (1,000 rows x 22 columns) |
| `train.csv` | Training split (800 rows), already preprocessed with engineered features and the `Tier` label |
| `test.csv` | Test split (200 rows), same format as `train.csv` |
| `fig1_class_distribution.png` ... `fig7_kmeans_elbow.png` | Figures produced by the notebook (see Section 6) |
| `IEEE Paper.pdf` | The research paper |

---

## 3. The dataset

### Raw file: `student_survey_data.csv`

| Column(s) | Type | Description |
|---|---|---|
| `Respondent_ID` | ID | Anonymous ID (`RESP-0001` ...). Not used for modeling |
| `Sex` | Categorical | Male, Female, Prefer not to say |
| `Grade_Level` | Categorical | Grade 7, 8, 9, 10 |
| `General_Average` | Target (text) | Self-reported grade bracket, converted into the 5 tiers |
| `Monthly_Household_Income` | Categorical | Below 10,000 / P10,001-20,000 / P20,001-P40,000 / Above P40,000 |
| `Caregiver_Education` | Categorical | Elementary / High School / College / Post-graduate |
| `Primary_Internet_Access` | Categorical | Mobile Data / Broadband / Wi-Fi / No regular internet connection |
| `SH1` - `SH7` | Likert 1-4 | **Study habit** items |
| `SF1` - `SF8` | Likert 1-4 | **Support factor** items |

### Survey items (Likert scale 1-4)

**Study habits**

| Code | Item |
|---|---|
| SH1 | Set daily study time |
| SH2 | Complete assignments on time |
| SH3 | Prepare for exams in advance |
| SH4 | Avoid social media distractions |
| SH5 | Have a quiet study space |
| SH6 | Take and review notes |
| SH7 | Ask questions / clarifications |

**Support factors**

| Code | Item |
|---|---|
| SF1 | Parental encouragement |
| SF2 | Family learning materials |
| SF3 | Peer academic help |
| SF4 | Peer motivation |
| SF5 | Access to tutors |
| SF6 | Tutorial session effectiveness |
| SF7 | Teacher accessibility |
| SF8 | School facilities |

### Engineered features

- `Study_Habit_Mean` = average of SH1-SH7
- `Support_Factor_Mean` = average of SF1-SF8

### Preprocessed splits: `train.csv` / `test.csv`

These contain the 15 Likert items, the 2 composite means, the 5 demographic columns, and the final `Tier` label (22 features + 1 label). They come from a stratified 80/20 split (seed 42).

| Tier | Total | Train | Test |
|---|---|---|---|
| Below 75 | 101 | 81 | 20 |
| 75-79 | 152 | 121 | 31 |
| 80-84 | 229 | 183 | 46 |
| 85-89 | 246 | 197 | 49 |
| 90+ | 272 | 218 | 54 |
| **All** | **1000** | **800** | **200** |

The classes are imbalanced: the majority class (`90+`) makes up only 27.2% of the data, so a model that always guesses it would score 27.2% accuracy. This is the baseline to beat.

---

## 4. What the program does (notebook walkthrough)

The notebook `student_performance_analysis.ipynb` is organized in 15 sections:

| # | Section | What it does |
|---|---|---|
| 1 | **Setup and configuration** | Imports libraries, sets the random seed (42), defines column lists, tier labels, colors, and a `savefig()` helper |
| 2 | **Load and inspect** | Reads the CSV and checks shape, duplicates, missing values, and data types (1000 x 22, no duplicates, no missing values) |
| 3 | **Cleaning and target encoding** | Verifies that Likert items are integers in 1-4; `to_tier()` converts raw grade labels (e.g. `"75%-79% (Fairly Satisfactory...)"`) into the 5 ordered tiers; adds `Tier` and `Tier_Code` (0-4) |
| 4 | **Exploratory data analysis** | Class distribution, descriptive statistics for the 15 items, and Figures 1-5 |
| 5 | **Feature engineering** | Creates the two composite means; builds a `ColumnTransformer` that standardizes numeric columns (`StandardScaler`) and one-hot encodes categorical columns (`OneHotEncoder`) |
| 6 | **Stratified 80/20 split** | Splits into train and test while preserving class proportions; defines 5-fold stratified cross-validation used everywhere |
| 7 | **Models and baselines** | Trains four classifiers with default settings inside leakage-safe `Pipeline`s |
| 8 | **Hyperparameter tuning** | `GridSearchCV` (5-fold, macro F1) for each model; the test set is never touched during tuning |
| 9 | **Model selection** | Picks the model with the best cross-validated macro F1 and reports a 95% confidence interval for its test accuracy |
| 10 | **Error analysis** | Confusion matrix (Figure 6), adjacent-tier error check, per-class precision/recall/F1, and inspection of individual misclassified students |
| 11 | **Ablation study** | Tests whether the two composite features actually improve cross-validated F1 |
| 12 | **K-Means clustering (extension)** | Elbow and silhouette analysis (Figure 7), cluster profiling, and agreement with grade tiers (Adjusted Rand Index, purity) |
| 13 | **Fairness check** | Compares accuracy and recall for the lowest tier by sex and household income |
| 14 | **Export and save model** | Writes `orange/train.csv` and `orange/test.csv` (for the Orange data-mining app) and saves the best pipeline to `model/grade_tier_pipeline.joblib`; reloads it as a smoke test |
| 15 | **Deployment sketch** | Writes a sample FastAPI service (`app.py`) exposing a `/predict` endpoint that returns the predicted tier and an at-risk flag |

### Models compared

| Model | Tuned hyperparameters (grid) | Selected |
|---|---|---|
| Logistic Regression | `C` in {0.01, 0.1, 1, 10, 100} | `C=1` |
| K-Nearest Neighbors | `n_neighbors` 3-15, `weights` uniform/distance | 11, uniform |
| Decision Tree | `max_depth` {2-7, None}, `min_samples_leaf` {1, 3, 5, 10} | depth 5, leaf 5 |
| SVM (RBF kernel) | `C` {0.1, 1, 10, 100}, `gamma` {scale, 0.1, 0.01, 0.001} | `C=1`, `gamma=scale` |

### Good practices used

- Preprocessing lives **inside pipelines**, so scaling and encoding are fit only on training folds (no data leakage)
- **Stratified** splitting and cross-validation to respect class imbalance
- **Macro-averaged** metrics so that small classes count as much as large ones
- Fixed random seed (42) for reproducibility
- Majority-class baseline, ablation study, error analysis, and fairness check

---

## 5. Results

### Model comparison (test set, macro-averaged)

| Model | Baseline Acc | Tuned Acc | Tuned F1 | CV F1 |
|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.745 | 0.728 | 0.647 |
| KNN | 0.625 | 0.580 | 0.535 | 0.557 |
| Decision Tree | 0.605 | 0.685 | 0.646 | 0.646 |
| **SVM (RBF)** | **0.760** | **0.760** | **0.739** | **0.679** |

**Selected model: SVM (RBF)** with a test accuracy of **76.0%** (95% CI about +/- 5.9 points), versus a 27.2% majority-class baseline.

### Per-class performance (SVM)

| Tier | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Below 75 | 0.722 | 0.650 | 0.684 | 20 |
| 75-79 | 0.655 | 0.613 | 0.633 | 31 |
| 80-84 | 0.760 | 0.826 | 0.792 | 46 |
| 85-89 | 0.735 | 0.735 | 0.735 | 49 |
| 90+ | 0.852 | 0.852 | 0.852 | 54 |

### Key findings

- **Every misclassification falls in a neighboring tier.** Of 200 test students, 152 were predicted correctly and the other 48 were off by exactly one tier; none were off by two or more.
- **Strongest predictors** (correlation with grade tier): daily study time (0.43), quiet study space (0.42), asking questions (0.40), access to tutors (0.38), and school facilities (0.37).
- **Composite features help slightly:** CV macro F1 rises from 0.658 to 0.679 (+0.021).
- **Missed at-risk students:** 7 `Below 75` students were predicted as `75-79` (borderline cases), and 5 `75-79` students were flagged as `Below 75` (false alarms). This is why the paper recommends an advisory tool tuned for recall.
- **Clustering:** K-Means found 2 natural groups (best silhouette at k=2): a high study-habit/support group dominated by 85+ students and a low group dominated by students below 85.
- **Fairness check:** Recall for the `Below 75` tier differs between groups (Female 0.375 vs Male 0.833), but the group sizes are very small (8 and 12 students), so these numbers are unstable and should be interpreted with caution.

---

## 6. Figures

| File | Shows |
|---|---|
| `fig1_class_distribution.png` | Number and percentage of students per grade tier |
| `fig2_study_time_boxplot.png` | Daily study time score by tier |
| `fig3_correlation_heatmap.png` | Correlations between all 15 survey items and the grade tier |
| `fig4_parental_support.png` | Parental encouragement versus grade tier |
| `fig5_peer_motivation_kde.png` | Peer motivation score by tier |
| `fig6_confusion_matrix.png` | Actual vs predicted tier for the best model |
| `fig7_kmeans_elbow.png` | K-Means inertia (elbow) and silhouette scores for k = 2 to 8 |

---

## 7. How to run

### Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn joblib jupyter
```

(Optional, only for the deployment sketch: `pip install fastapi uvicorn`)

### Steps

1. Clone or download this repository and open a terminal in its folder.
2. Start Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `student_performance_analysis.ipynb` and choose **Run > Run All Cells**.
4. Outputs created while running:
   - `figures/` - all figures (300 dpi)
   - `orange/train.csv`, `orange/test.csv` - splits for the Orange app
   - `model/grade_tier_pipeline.joblib` - the trained SVM pipeline
   - `app.py` - the sample FastAPI service

> Make sure `student_survey_data.csv` is in the same folder as the notebook. Set `EXTENDED_GRIDS = True` in Section 1 for a wider hyperparameter search (slower).

### Using the saved model

```python
import joblib, pandas as pd

model = joblib.load("model/grade_tier_pipeline.joblib")

# One row with the 22 feature columns (same names as train.csv, without "Tier")
student = pd.read_csv("test.csv").drop(columns=["Tier"]).iloc[[0]]
print(model.predict(student)[0])   # e.g. "Below 75"
```

### Running the sample API (optional)

```bash
uvicorn app:app --reload
```

Then send a `POST` request to `/predict` with a `record` containing the demographic fields and the SH1-SH7 and SF1-SF8 scores. The response contains the predicted tier. If the model supports probabilities, it also returns them with an `at_risk_flag`.

> This API is a **sketch** for the paper's deployment section, not a tested production service. The default SVM does not output probabilities unless refit with `probability=True`; Logistic Regression does.

---

## 8. Limitations and ethical notes

- **Self-reported grades** may contain errors or bias.
- **Single school, single survey period** (November 2026), so results may not generalize to other schools.
- **Small test set** (200 students; only 20 in the lowest tier), so metrics have wide uncertainty.
- Predictions should be used to **offer support**, never to label, rank, or penalize students.
- The fairness check shows recall differences between groups that cannot be confirmed with such small samples. Any real deployment should audit performance by group first.

---

## 9. Authors

| Name | Role |
|---|---|
| Joshua A. Calalo | Data Engineer |
| Princess P. Mendoza | Project and Documentation Lead |
| Camille L. Million | Data Analyst |
| Rowell Joseph A. Tan | Machine Learning Engineering |

Lipa City, Batangas, Region IV-A, Philippines
