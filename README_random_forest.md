# 🌲 Rain Prediction in Australia using Random Forest

A machine learning project that predicts whether it will **rain tomorrow** in Australia using daily weather data and a **Random Forest** classifier in Python, including hyperparameter tuning and feature importance analysis.

---

## 📌 Overview

This is a **binary classification** problem: given today's weather, will it rain tomorrow (Yes / No)? The project prepares about 10 years of weather data from 49 locations, trains a Random Forest, tunes its settings to reduce overfitting, and identifies which weather measurements matter most.

**Workflow:** Load data → Clean and engineer features → Train / test split → Train Random Forest → Tune hyperparameters → Evaluate → Feature importance

---

## 📂 Dataset

| Item | Details |
|---|---|
| File | `AUS_weather.csv` |
| Records | 145,460 daily observations (142,193 after removing rows with no target) |
| Original columns | 23 |
| Locations | 49 weather stations across Australia |
| Period | December 2008 to June 2017 |
| Target | `RainTomorrow` (Yes = 1, No = 0) |
| Class balance | About 22% rainy days (31,877) vs. 78% dry days (110,316) |

---

## 📚 Libraries

| Library | Purpose |
|---|---|
| **Pandas** | Data loading and cleaning |
| **NumPy** | Numerical operations |
| **Scikit-learn** | Imputation, train/test split, Random Forest, Decision Tree, GridSearchCV, evaluation |
| **Matplotlib** | Plotting |
| **Seaborn** | Feature importance chart |

---

## 🔄 Steps

1. **Data understanding:** checked shape, data types, summary statistics and missing values
2. **Handling missing data**
   - Dropped rows where the target was missing
   - Created "missing" flag columns for `Sunshine`, `Evaporation`, `Cloud9am` and `Cloud3pm`, then dropped those four columns because they were missing roughly 38–48% of their values
   - Filled the remaining missing numeric values with the **median**, learned from training data only
3. **Feature engineering**
   - Converted `RainToday` and `RainTomorrow` to 1/0
   - Split `Date` into `Year`, `Month` and `Day`
   - Converted the three wind direction columns into **sine and cosine** values, since compass directions form a circle
   - Replaced `Location` with each city's **historical rain rate**, calculated from training data only to avoid data leakage
4. **Train / test split:** 80% training, 20% testing
5. **Model training:** trained a `RandomForestClassifier` and visualized individual trees
6. **Hyperparameter tuning:** tested the effect of `max_depth`, `max_features`, `n_estimators`, `min_samples_split / leaf`, `max_samples`, `bootstrap` and `class_weight`. Used **GridSearchCV** to tune class weights and plotted training vs. validation error against tree depth.
7. **Evaluation:** confusion matrix, classification report and accuracy on both training and test sets
8. **Feature importance:** ranked the weather features by how much they contribute to predictions

---

## 📈 Results

### Final model performance

| Metric | Training | Test |
|---|---|---|
| **Accuracy** | 85.0% | **84.0%** |

**Test set performance by class**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| No Rain (0) | 0.87 | 0.93 | 0.90 |
| Rain (1) | 0.69 | 0.52 | 0.60 |

**Test confusion matrix**

| | Predicted No Rain | Predicted Rain |
|---|---|---|
| **Actual No Rain** | 20,546 | 1,502 |
| **Actual Rain** | 3,036 | 3,355 |

### Why tuning mattered

| Model | Train accuracy | Test accuracy |
|---|---|---|
| Default Random Forest (no depth limit) | 100.0% | 85.6% |
| `max_depth = 5` | 83.6% | 83.2% |
| `max_depth = 10` | 86.6% | 84.8% |
| `max_depth = 25` | 99.9% | 85.6% |
| **Final model** (`max_depth = 8`, rain class weight 1.5) | **85.0%** | **84.0%** |

The default forest memorizes the training data (about 100% training accuracy). The final model gives up about 1.5 points of test accuracy in exchange for a much smaller gap between training and test, and it gives extra weight to the rarer rainy class. The depth-vs-error chart also showed validation error was lowest at a depth of about 8.

### Most important features

| Rank | Feature | Importance |
|---|---|---|
| 1 | `Humidity3pm` | 17.6% |
| 2 | `Pressure3pm` | 6.0% |
| 3 | `Rainfall` | 5.7% |
| 4 | `Humidity9am` | 5.7% |
| 5 | `Pressure9am` | 5.6% |

**Key takeaways**
- **Afternoon humidity is by far the strongest predictor** of next-day rain, about three times more important than any other feature
- Accuracy of 84% beats the 78% you would get by always predicting "no rain"
- The model finds about **52% of rainy days**, so there is still room to improve on the minority class

### 🔭 Limitations and Next Steps
- [ ] Fix the ROC curve cells: they currently use the Decision Tree's probabilities, and AUC is calculated from predicted classes instead of predicted probabilities of the Random Forest
- [ ] Use cross-validation for the full hyperparameter search, not only for class weights
- [ ] Adjust the decision threshold to improve rain recall
- [ ] Try gradient boosting models (XGBoost, LightGBM) and compare with Logistic Regression

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

**2. Install the required libraries**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**3. Launch the notebook**
```bash
jupyter notebook Rand_Forest_ML.ipynb
```
Run all cells from top to bottom. The notebook reads a file named `AUS_weather.csv`, so keep it in the same folder as the notebook.

---

## 📁 Project Structure

```
├── AUS_weather.csv         # Dataset
├── Rand_Forest_ML.ipynb    # Notebook (features, Random Forest, tuning, evaluation)
└── README.md
```

---

## 👤 Author

**Arun D**
🔗 [www.linkedin.com/in/arun-durai-d162005](https://www.linkedin.com/in/arun-durai-d162005)
