"""
STUDENT EXPENSE CATEGORY PREDICTOR — INDIA

Keep this file and student_expense_predictor_india.csv in the same folder.

Install:
    py -m pip install pandas scikit-learn matplotlib joblib

Run:
    py student_expense_predictor.py
"""

from pathlib import Path
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "student_expense_predictor_india.csv"
MODEL_FILE = BASE_DIR / "student_expense_category_model.joblib"

# 1. Load dataset
if not DATA_FILE.exists():
    print("Dataset not found. Put student_expense_predictor_india.csv beside this Python file.")
    sys.exit(1)

data = pd.read_csv(DATA_FILE)
TARGET = "expense_category"

if TARGET not in data.columns:
    raise ValueError(f"Missing target column: {TARGET}")

# Names and transaction IDs are identifiers, not useful prediction features.
drop_cols = [c for c in ["transaction_id", "student_name"] if c in data.columns]
X = data.drop(columns=drop_cols + [TARGET])
y = data[TARGET]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# 2. Prepare numeric and text/categorical data
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, numeric_features),
    ("categorical", categorical_pipe, categorical_features)
])

# 3. Create model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2
    ))
])

# 4. Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Train
print("\nTraining model...")
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows : {len(X_test)}")
print(f"Accuracy     : {accuracy * 100:.2f}%")
print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, xticks_rotation=45, cmap="Blues"
)
plt.title("Student Expense Category Predictor")
plt.tight_layout()
plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
plt.show()

# 7. Save trained pipeline (includes preprocessing)
joblib.dump(model, MODEL_FILE)
print(f"Saved trained model: {MODEL_FILE.name}")
print("Saved confusion matrix: confusion_matrix.png")


def choose_value(column):
    """Display valid dataset options for a categorical feature."""
    options = sorted(data[column].dropna().astype(str).unique().tolist())
    print(f"\n{column.replace('_', ' ').title()}:")
    for i, option in enumerate(options, 1):
        print(f"{i}. {option}")
    while True:
        answer = input("Choose option number: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print("Invalid selection. Try again.")


def get_numeric_value(column):
    prompts = {
        "age": "Student age in years: ",
        "monthly_income_inr": "Monthly income / pocket money (₹): ",
        "expense_amount_inr": "Expense amount (₹): "
    }
    prompt = prompts.get(column, f"{column}: ")
    while True:
        try:
            value = float(input(prompt))
            if value < 0:
                print("Enter zero or a positive value.")
                continue
            return value
        except ValueError:
            print("Please enter a valid number.")


def predict_new_expense():
    print("\n========== ENTER A NEW EXPENSE ==========")
    new_row = {}

    for column in X.columns:
        if column in numeric_features:
            new_row[column] = get_numeric_value(column)
        elif column == "merchant_or_place":
            new_row[column] = input(
                "Merchant/place (e.g. College Canteen, HRTC Bus, Bookshop): "
            ).strip() or "Other"
        else:
            new_row[column] = choose_value(column)

    new_data = pd.DataFrame([new_row], columns=X.columns)
    predicted = model.predict(new_data)[0]

    print("\n========== FINAL PREDICTION ==========")
    print(f"Predicted category: {predicted}")

    # These are model scores, not guaranteed calibrated probabilities.
    scores = model.predict_proba(new_data)[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted(zip(classes, scores), key=lambda item: item[1], reverse=True)
    print("\nTop model scores:")
    for category, score in ranked[:3]:
        print(f"{category}: {score * 100:.1f}%")

    print("\nReminder: the supplied dataset is synthetic and for demonstration.")


while True:
    predict_new_expense()
    again = input("\nPredict another expense? (yes/no): ").strip().lower()
    if again not in ("yes", "y"):
        print("Thank you for using Student Expense Category Predictor!")
        break
