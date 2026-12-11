# Machine Learning Based Access Control

A prototype that learns from past access decisions and predicts whether a new
access request will be approved or denied. A simple policy then turns the
model's confidence into **approve**, **deny**, or **review** (send to a person).

Built for CPSC 303 using the Amazon Employee Access dataset.

## What it does

1. Trains three models on past requests: a dummy baseline, a Random Forest,
   and CatBoost.
2. Compares them on requests they never saw, using ROC-AUC and how many denied
   requests each one catches (accuracy alone is misleading because about 94%
   of requests are approved).
3. Saves the best model (CatBoost) and uses it to decide on new requests.

## Project files

```
access-control-ml/
  amazon_employee_dataset.csv   the data (ACTION + 9 ID columns + an id column)
  train_model.py                trains, compares, and saves the best model
  predict.py                    approve / deny / review demo on unseen requests
```

Files created when you run the scripts:

```
  access_control_model.joblib   the saved best model
  model_scores.csv              ROC-AUC of each model
  feature_importance.csv        importance of each column
```

## Setup

1. Install Python 3 (this was built on Python 3.14, macOS).
2. Put all the files above in one folder and open a terminal there.
3. Install the packages:

   ```
   python3 -m pip install pandas scikit-learn catboost joblib matplotlib
   ```

## How to run (in this order)

```
python3 train_model.py     # about a minute or two; prints results, saves the model
python3 predict.py         # decisions for 10 requests the model never trained on
```

`train_model.py` must run first, because the other script load the files it saves.

## The data

- Target: `target` (1 = approved, 0 = denied).
- Inputs: nine anonymized ID columns: `RESOURCE`, `MGR_ID`, `ROLE_ROLLUP_1`,
  `ROLE_ROLLUP_2`, `ROLE_DEPTNAME`, `ROLE_TITLE`, `ROLE_FAMILY_DESC`,
  `ROLE_FAMILY`, `ROLE_CODE`.
- The file also has an `id` column. It is only a row label, so every script
  drops it right after reading the file:
  `data = data.drop(columns=["id"])`
- 32,769 requests: 30,872 approved (94.2%) and 1,897 denied (5.8%).
- The ID numbers have no numeric meaning, so they are treated as categories.

## How it works

**train_model.py**
- Splits the data 80/20 (stratified, `random_state=42`): 26,215 to train,
  6,554 to test. The test requests are never used for training.
- Dummy: always predicts "approved". Random Forest: 200 trees, balanced class
  weights. CatBoost: 500 iterations, learning rate 0.05, balanced class
  weights, all nine columns declared categorical.
- Prints the confusion matrix, precision, recall, and ROC-AUC for each model,
  picks the best by ROC-AUC (ignoring the dummy), tries cutoffs from 0.3 to
  0.9, prints CatBoost's feature importance, and saves the best model.

**predict.py**
- `check_access(request)` loads the model and gets the chance the request is
  approved, then decides:
  - 0.90 or higher: **approve**
  - 0.30 or lower: **deny**
  - in between: **review** (a person decides)
- The demo runs it on 10 test requests (5 truly approved, 5 truly denied).
  These numbers can be changed at the top of the function.

## Troubleshooting

- `pip: command not found`: use `python3 -m pip

## AI Disclosure
- I used AI to help make this readme. I also used it to debug errors when coding that I did not understand. I also used it to fix grammer on my report.
