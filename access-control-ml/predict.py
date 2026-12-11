import joblib # Loads the trained model that train_model.py saved to a file.
import pandas as pd # pandas makes tables. We use it to read data so the model can understand
from sklearn.model_selection import train_test_split # Splits the data the same way train_model.py did, so we can find new requests

def check_access(request):

    model = joblib.load("access_control_model.joblib")
    request_table = pd.DataFrame([request])
    approve_chance = float(model.predict_proba(request_table)[0][1])

    if approve_chance >= 0.90:
        decision = "approve"
    elif approve_chance <= 0.30:
        decision = "deny"
    else:
        decision = "review"

    return {"decision": decision, "approval_probability": round(approve_chance, 3)}


def main():
    data = pd.read_csv("Amazon_employee_access.csv")
    data = data.drop(columns=["id"])
    x = data.drop(columns=["target"])
    y = data["target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42)

    approved_requests = x_test[y_test == 1].head(5)
    denied_requests = x_test[y_test == 0].head(5)

    print("Requests that were REALLY approved:")
    for i in range(5):
        # .iloc[i] grabs row number i from the table
        request = approved_requests.iloc[i]
        result = check_access(request)
        print("  Model decision:", result["decision"],
              "| approval chance:", result["approval_probability"])

    print("Requests that were REALLY denied:")
    for i in range(5):
        request = denied_requests.iloc[i]
        result = check_access(request)
        print("  Model decision:", result["decision"],
              "| approval chance:", result["approval_probability"])


main()
