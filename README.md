# Predicting Daily Emotional Wellbeing Using Digital Gaming Behavior Variables on Steam

This project investigates whether short-term emotional wellbeing can be predicted using demographic, contextual, and digital gaming behavioral variables derived from Steam telemetry data from the Open Play dataset.

The project applies multiple machine learning models, including Ridge Regression, Random Forest, XGBoost, and Support Vector Regression (SVR), to predict daily affective valence using longitudinal gaming trace data.

---

# Project Structure

```text
PROJECT/
│
├── __pycache__/
├── eda_v2_steam_subset/
├── gender_subgroup_results/
├── hypertune_results/
├── modeling_results_v2/
├── open-play-1.1.0/
├── previous_results/
│
├── build_model_outputs_report.py
├── dataset_build.py
├── dataset_buildv2.py
├── eda_v2.py
├── gender_subgroup_analysis.py
├── hypertune.py
├── model_v2.py
├── modeling_steam.csv.gz
├── README.md
```

---

# Dataset

The original raw dataset is stored in:

```text
open-play-1.1.0/data/raw/
```

This project specifically uses the Steam subset of the Open Play dataset.

---

# Reproducing the Project

## Step 1 — Build the merged dataset

Run:

```bash
python dataset_buildv2.py
```

This script performs:

- Raw data cleaning
- Steam telemetry preprocessing
- Hourly gameplay aggregation
- 24-hour gameplay feature aggregation
- Dataset merging
- Creation of the merged dataset

The script generates the processed merged dataset used for subsequent analysis and modeling.

---

## Step 2 — Exploratory Data Analysis (EDA)

Run:

```bash
python eda_v2.py
```

This script performs exploratory data analysis, including:

- Target variable diagnostics
- Missingness analysis
- Correlation analysis
- Numerical feature visualization
- Categorical variable frequency analysis
- Dataset inspection

EDA outputs are saved in:

```text
eda_v2_steam_subset/
```

---

## Step 3 — Hyperparameter Tuning

Run:

```bash
python hypertune.py
```

This script performs hyperparameter tuning for:

- Ridge Regression
- Random Forest
- XGBoost
- Support Vector Regression (SVR)

Tuning results are saved in:

```text
hypertune_results/
```

After tuning, the best-performing parameters should be manually updated in:

```text
model_v2.py
```

---

## Step 4 — Model Training and Evaluation

Run:

```bash
python model_v2.py
```

This script first selects the final modeling features from the merged dataset and creates:

```text
modeling_steam.csv.gz
```

The script then:

- Trains machine learning models
- Evaluates predictive performance
- Saves model outputs
- Generates feature importance results
- Produces model evaluation visualizations

Results are saved in:

```text
modeling_results_v2/
```

---

## Step 5 — Gender Subgroup Analysis

Run:

```bash
python gender_subgroup_analysis.py
```

This script performs subgroup modeling separately for:

- Man
- Woman

using the same modeling dataset:

```text
modeling_steam.csv.gz
```

The subgroup analysis includes:

- Independent model training
- Predictive performance comparison
- Feature importance comparison

Results are saved in:

```text
gender_subgroup_results/
```

---

# Main Libraries

This project was implemented in Python using:

- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- python-docx

---

# Research Objective

The primary goal of this project is to investigate:

> To what extent can machine learning models predict short-term emotional wellbeing using demographic, contextual, and gaming behavioral variables derived from Steam gameplay telemetry data?

The target variable used in this project is:

```text
affective_valence
```

derived from the Open Play daily survey dataset.

---

# Outputs

The project produces:

- Cleaned merged datasets
- Modeling datasets
- EDA visualizations
- Hyperparameter tuning results
- Model performance metrics
- Feature importance analysis
- Gender subgroup comparison results