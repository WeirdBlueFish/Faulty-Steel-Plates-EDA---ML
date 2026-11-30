# Surface Fault Classification on Steel Plates

## 1. Problem Overview & Dataset
This project classifies seven types of surface defects on steel plates using geometric, positional, intensity, and plate-thickness features from the UCI / Semeion **Faulty Steel Plates** dataset.
* **Samples:** 1,941 records with no missing values.
* **Features:** 27 numeric features describing defect bounding coordinates, perimeter, pixel area, luminosity indices, and steel plate properties.
* **Target Classes (7):** `Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, and `Other_Faults`.

---

## 2. Workflow & Methodology

### Phase 1: Data Loading & Label Sanity Check
* Inspected dataset dimensions, data types, and missing values.
* Verified row-wise sums across the seven binary target columns (`sum(axis=1)`) and consolidated them into a single `Fault_Type` label via `idxmax(axis=1)`.

### Phase 2: Exploratory Data Analysis (EDA)
* **Class Imbalance:** The ratio between the largest and smallest classes is roughly `12.24:1`, making `Macro F1` a primary evaluation metric to avoid masking weak performance on minority or harder classes.
* **Skewness & Scale:** Features such as `Y_Perimeter`, `X_Perimeter`, and `Pixels_Areas` exhibit strong positive skewness across widely varying numeric scales.
* **Feature Correlation:** Examined correlation structure to identify redundant or complementary features (such as positional bounds and binary steel-type indicators).

### Phase 3: Preprocessing & Leakage Prevention
* Separated the 27 numeric features (`X`) from the target label (`y`).
* Split data into train and test sets (`test_size=0.2`, `random_state=42`, `stratify=y`) to preserve class proportions.
* Wrapped `RobustScaler` inside a scikit-learn `Pipeline` so scaling parameters are fit strictly on training folds and never leak test information.

### Phase 4: Baseline Model
* Trained a `LogisticRegression` pipeline as a benchmark.
* **Test Performance:** `Accuracy ≈ 0.7249`, `Macro F1 ≈ 0.7281`.
* `K_Scatch` and `Stains` performed strongly, whereas `Pastry` and `Bumps` remained key bottlenecks.

### Phase 5: Model Comparison & Hyperparameter Tuning
* Evaluated `RandomForestClassifier`, `HistGradientBoostingClassifier`, and `SVC` using `StratifiedKFold` cross-validation with `scoring="f1_macro"`.
* Selected `HistGradientBoostingClassifier` (`Mean Macro F1 ≈ 0.8136` in CV) due to strong performance on non-linear feature interactions.
* Tuned hyperparameters via `GridSearchCV` (`scoring="f1_macro"`) and evaluated the final estimator on the held-out test set.

---

## 3. Results & Feature Importance

| Metric | Baseline (`LogisticRegression`) | Tuned (`HistGradientBoosting`) |
| :--- | :---: | :---: |
| **Test Accuracy** | `0.7249` | `0.7969` |
| **Test Macro F1** | `0.7281` | `0.8060` |

* **Permutation Importance:** `Steel_Plate_Thickness` had the largest impact on `Macro F1`, followed by `Length_of_Conveyer`, `TypeOfSteel_A300`, and shape/luminosity indicators (`Pixels_Areas`, `Square_Index`, `Orientation_Index`, `Edges_Y_Index`).
* **Remaining Bottleneck:** `Pastry` remains the lowest-scoring class on the test set and is a natural target for feature engineering or sample/class weighting in future iterations.

---

## 4. Persistence & Inference
* Serialized the end-to-end pipeline with `joblib` (`faulty_steel_hgb_model.joblib`).
* Implemented `predict_steel_fault` to validate and align input columns (`dict` or `DataFrame`) and return the predicted class, confidence score, and sorted probability distribution across all seven fault types.

---

## 5. Repository Structure
```text
faulty-steel-plates-classification/
├── data/
│   └── faults.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   └── predict.py
├── models/
│   └── faulty_steel_hgb_model.joblib
├── README.md
└── requirements.txt
```