import pandas as pd # pandas loads data into a table that is readable
import joblib # joblib saves a trained model to a file, and loads it back later for predict.py.
from catboost import CatBoostClassifier # CatBoost is a machine learning model that is especially good at columns that are categories (like our ID numbers). We create one in main().
from sklearn.model_selection import train_test_split # Splits our data into a training part and a testing part.
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier # A model made of many decision trees that each vote
from sklearn.metrics import confusion_matrix # Counts how many guesses were right and wrong
from sklearn.metrics import classification_report # Prints precision, recall and F1 
from sklearn.metrics import roc_auc_score 
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score


def test_model(name, model, x_test, y_test):

    # predict() gives the model's final answer for each request: 0 or 1
    predictions = model.predict(x_test)

    # predict_proba() gives the chance (0 to 1) that each request is approved.
    approve_chances = model.predict_proba(x_test)[:, 1]
    score = roc_auc_score(y_test, approve_chances)

    print("---", name, "---")
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))
    print("ROC-AUC:", round(score, 4))
    print()
    return score


def try_cutoffs(model, x_test, y_test):
    approve_chances = model.predict_proba(x_test)[:, 1]

    print("Trying different cutoffs (flag as denied if approval chance is below the cutoff):")

    for cutoff in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        predictions = (approve_chances >= cutoff).astype(int)

        precision = precision_score(y_test, predictions, pos_label=0, zero_division=0)
        recall = recall_score(y_test, predictions, pos_label=0, zero_division=0)

        print("cutoff", cutoff,
              "| denied precision:", round(precision, 2),
              "| denied recall:", round(recall, 2))
    print()

def main():
    data = pd.read_csv("Amazon_employee_access.csv") #load data from train
    data = data.drop(columns=["id"])

    x = data.drop(columns=["target"]) #the inputs except target
    y = data["target"] #the predicted answers

    #   test_size=0.2: 20% of the rows go to testing
    #   stratify=y:keep the same share of denied requests in both sets
    #   random_state=42:makes the split the same every time we run it
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42)

    # class_weight="balanced" tells the model that denied requests are rare but important
    # columns are ID numbers, not real amounts. 
    models = { #create the models
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42),
        "CatBoost": CatBoostClassifier(
            iterations=500, learning_rate=0.05, auto_class_weights="Balanced",
            cat_features=list(x.columns), random_seed=42, verbose=0),
    }

    # Train each model, test it, and keep track of the scores.
    names = []
    scores = []
    for name in models:
        model = models[name]

        model.fit(x_train, y_train) #the training part

        score = test_model(name, model, x_test, y_test) #the testing part

        names.append(name)
        scores.append(score)

    best_name = ""
    best_score = 0
    for i in range(len(names)):
        if names[i] != "Dummy" and scores[i] > best_score: #determine the bes model
            best_name = names[i]
            best_score = scores[i]

    best_model = models[best_name]
    print("Best model:", best_name)
    print()

    try_cutoffs(best_model, x_test, y_test) #try different cutoffs

    # determine which features have importance
    if best_name == "CatBoost":
        importance = best_model.get_feature_importance()
    else:
        importance = best_model.feature_importances_

    print("How important each column was (bigger = more important):")
    for i in range(len(x.columns)):
        print(x.columns[i], ":", round(importance[i], 3))

    # save the data
    pd.DataFrame({"model": names, "roc_auc": scores}).to_csv(
        "model_scores.csv", index=False)
    pd.DataFrame({"column": list(x.columns), "importance": importance}).to_csv(
        "feature_importance.csv", index=False)

    # saved the best model
    joblib.dump(best_model, "access_control_model.joblib")
    print()
    print("Saved the best model.")


main()
