# Student Performance Predictor

Estimating students' final mathematics grades from background and lifestyle data using machine learning.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/Student_Performance_Predictor.ipynb)

> **Educational prototype.** This project is for learning and research. It must not be used to make decisions about real students.

---

## Project Overview

This is a supervised machine learning **regression** project. It uses the UCI Student Performance dataset (mathematics subset) to investigate how well a student's final grade (`G3`, scale 0 to 20) can be estimated from demographic, family, school, social and lifestyle information.

The notebook follows a complete workflow: data inspection, exploratory analysis, a leak-free preprocessing pipeline, baseline comparison, cross-validated model selection, honest test-set evaluation, error analysis, feature importance, tuning and model saving.

## Problem Statement

Can a student's final mathematics grade be estimated **without knowing their earlier grades**, using only background and lifestyle characteristics? And how does this change when earlier-period grades are available?

## Objectives

- Explore and understand the dataset, including unusual values such as zero grades
- Build a preprocessing and modelling pipeline that avoids data leakage
- Compare machine learning models against a simple baseline
- Evaluate honestly on an untouched test set
- Interpret which features the model relies on, without claiming causation
- Save a reusable model that includes its preprocessing

## Dataset

- **Name:** UCI Student Performance dataset, mathematics subset (`student-mat.csv`)
- **Size:** 395 students, 33 columns
- **Origin:** students from Portuguese secondary schools
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Loaded from:** `https://raw.githubusercontent.com/skkoh3/Student_performance_UCI/master/student-mat.csv`

**Attribution:** P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* In A. Brito and J. Teixeira (Eds.), Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008, EUROSIS.

Please check the UCI page for the dataset's license and terms of use.

**Context warning:** this data is **not** from Indian engineering students or from any university. The model has not been validated for any other population.

## Technologies Used

- Python (Google Colab)
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- Joblib

## Project Workflow

1. Load and inspect the data
2. Data quality checks (missing values, duplicates)
3. Analyse the target `G3` and investigate zero grades
4. Explore feature distributions and correlations
5. Split into 80% training / 20% testing (`random_state=42`)
6. Build a preprocessing pipeline (imputation, scaling, one-hot encoding)
7. Compare a baseline and four regression models using 5-fold cross-validation
8. Evaluate the chosen model once on the test set
9. Analyse errors and compute permutation feature importance
10. Tune hyperparameters with cross-validation and check overfitting
11. Run a second scenario that includes previous grades (`G1`, `G2`)
12. Save and reload the full pipeline with Joblib

## Model Development Approach

- **Main model:** uses only background and lifestyle features. `G1`, `G2` and `G3` are excluded from the inputs.
- **Optional second scenario:** includes `G1` and `G2`. This answers a different question (final grade when earlier grades are already known) and is **not** directly comparable to the main model.
- **Baseline:** `DummyRegressor` predicting the training mean.
- **Models compared:** Ridge, Random Forest, Extra Trees, Gradient Boosting.
- **Pipeline:** preprocessing and model are combined in a scikit-learn `Pipeline`, so preprocessing is fitted on training data only.
- **Model selection:** by cross-validation on the training set only. The test set was not used for model selection or tuning decisions.

## Evaluation Metrics

- **MAE** (Mean Absolute Error): average error in grade points
- **RMSE** (Root Mean Squared Error): like MAE but penalises large errors more
- **R2:** share of grade variation explained (0 means no better than predicting the average; negative means worse)

## Results

All numbers come from the notebook run with `random_state=42`.

### Main model (without `G1` and `G2`): cross-validation on training data

| Model | CV MAE | CV RMSE | CV R2 |
|---|---|---|---|
| Baseline (mean) | 3.403 | 4.563 | -0.035 |
| Ridge | 3.506 | 4.584 | -0.080 |
| **Random Forest** | **2.934** | **3.925** | **0.212** |
| Extra Trees | 3.384 | 4.615 | -0.095 |
| Gradient Boosting | 3.168 | 4.043 | 0.158 |

### Main model: test set (79 students)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline | 3.646 | 4.550 | -0.010 |
| **Random Forest (final model, untuned)** | **3.010** | **3.765** | **0.309** |
| Random Forest (tuned, for comparison) | 3.190 | 3.947 | 0.240 |

The untuned Random Forest was kept as the final model because tuning gave no clear gain in cross-validation (tuned CV RMSE 3.901 vs 3.925 untuned).

### Second scenario (with `G1` and `G2`): cross-validation only

| Model | CV MAE | CV RMSE | CV R2 |
|---|---|---|---|
| Baseline (mean) | 3.403 | 4.563 | -0.035 |
| Ridge | 1.381 | 1.977 | 0.806 |
| **Random Forest** | **0.939** | **1.478** | **0.892** |
| Extra Trees | 1.035 | 1.578 | 0.876 |
| Gradient Boosting | 1.039 | 1.579 | 0.876 |

## Important Findings

- **Without earlier grades, the model is only moderately useful.** Random Forest cut average error from about 3.65 to 3.01 grade points on the test set (R2 0.31 vs about 0). Cross-validation R2 was about 0.21 with notable variation between folds, so treat the test R2 as optimistic.
- **Ridge and Extra Trees did not beat the baseline** in cross-validation.
- **Zero grades are the main weakness.** 38 of 395 students have `G3 = 0`. The model's average error on them is 7.74 points vs 2.69 for the other students. All 38 also show 0 absences, and the reason for these zeros is unknown from the data.
- **Most important features (permutation importance):** `failures` and `absences`, followed by smaller contributions from `goout`, `sex` and `schoolsup`. This shows what the model relies on, **not** what causes grades.
- **Tuning did not meaningfully help.** The tuned model also showed signs of overfitting (training R2 about 0.60 vs cross-validation R2 about 0.23).
- **Including `G1` and `G2` raises cross-validation R2 to about 0.89.** This mostly reflects that earlier grades predict later grades, and says little about background or lifestyle factors.

## Limitations

- Small dataset (395 students) and a small test set (79 students), so results are noisy
- Data from Portuguese secondary schools; results do not automatically generalise to other countries, ages or university students
- Unexplained zero grades that the model cannot predict
- Many features are self-reported survey answers
- Feature importance is predictive association, **not causation**
- A single train/test split was used for the final test evaluation
- Not validated on any other group of students and not suitable for high-stakes decisions

## Repository Structure

```
.
├── Student_Performance_Predictor.ipynb
├── student_performance_pipeline.joblib
├── requirements.txt
└── README.md
```

## How to Run

**Option 1: Google Colab (easiest)**
1. Click the "Open in Colab" badge above
2. Choose **Runtime > Run all**
3. The dataset loads automatically from a URL

**Option 2: Locally**
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install -r requirements.txt
jupyter notebook Student_Performance_Predictor.ipynb
```

## Using the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("student_performance_pipeline.joblib")

url = "https://raw.githubusercontent.com/skkoh3/Student_performance_UCI/master/student-mat.csv"
df = pd.read_csv(url, sep=";")

# Input must have the same 30 feature columns used in training
student = df.drop(columns=["G1", "G2", "G3"]).iloc[[0]]
print("Predicted G3:", model.predict(student)[0].round(1))
```

- Load the model with the same scikit-learn version it was saved with (1.6.1)
- Only load `.joblib` files from sources you trust

## Future Improvements

- Handle the zero-grade group separately (for example, predict likely dropouts first)
- Add distribution plots for numeric features
- Use repeated cross-validation for more stable estimates
- Explore partial dependence plots or SHAP
- Test on the Portuguese-language subset of the dataset
- Build a small interactive app (planned as a later phase)

## Author

Sushant Terdal, BTech student (Artificial Intelligence and Machine Learning)
[GitHub](https://github.com/Sushant-0812) | [LinkedIn](https://www.linkedin.com/in/sushant-terdal-6890b637a/)
