# ==========================================
# CUSTOMER RESPONSE PREDICTION SYSTEM
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv('bank.csv')

# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

label_encoders = {}

categorical_columns = [
    'job',
    'marital',
    'education',
    'default',
    'housing',
    'loan',
    'contact',
    'month',
    'poutcome',
    'deposit'
]

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop('deposit', axis=1)
y = df['deposit']

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# MODEL TRAINING
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

print("====================================")
print("CUSTOMER RESPONSE PREDICTION SYSTEM")
print("====================================")

print("Dataset Shape:", df.shape)

print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# USER INPUT SECTION
# ==========================================

print("\n====================================")
print("CUSTOMER RESPONSE CHECKER")
print("====================================")

customer_name = input("Enter Customer Name: ")

print("\nAvailable Jobs:")
print(list(label_encoders['job'].classes_))

print("\nAvailable Marital Status:")
print(list(label_encoders['marital'].classes_))

print("\nAvailable Education:")
print(list(label_encoders['education'].classes_))

age = int(input("\nAge: "))
job = input("Job: ").strip().lower()
marital = input("Marital Status: ").strip().lower()
education = input("Education: ").strip().lower()

balance = float(input("Bank Balance: "))

housing = input("Housing Loan (yes/no): ").strip().lower()
loan = input("Personal Loan (yes/no): ").strip().lower()

# ==========================================
# DEFAULT VALUES
# ==========================================

default = "no"
contact = "cellular"
day = 15
month = "may"
duration = 300
campaign = 1
pdays = -1
previous = 0
poutcome = "unknown"

# ==========================================
# PREDICTION
# ==========================================

try:

    user_data = pd.DataFrame({

        'age': [age],

        'job': [
            label_encoders['job'].transform([job])[0]
        ],

        'marital': [
            label_encoders['marital'].transform([marital])[0]
        ],

        'education': [
            label_encoders['education'].transform([education])[0]
        ],

        'default': [
            label_encoders['default'].transform([default])[0]
        ],

        'balance': [balance],

        'housing': [
            label_encoders['housing'].transform([housing])[0]
        ],

        'loan': [
            label_encoders['loan'].transform([loan])[0]
        ],

        'contact': [
            label_encoders['contact'].transform([contact])[0]
        ],

        'day': [day],

        'month': [
            label_encoders['month'].transform([month])[0]
        ],

        'duration': [duration],

        'campaign': [campaign],

        'pdays': [pdays],

        'previous': [previous],

        'poutcome': [
            label_encoders['poutcome'].transform([poutcome])[0]
        ]
    })

    prediction = model.predict(user_data)

    result = label_encoders['deposit'].inverse_transform(prediction)

    print("\n====================================")
    print("CUSTOMER RESPONSE PREDICTION RESULT")
    print("====================================")

    print("Customer Name:", customer_name)

    if result[0] == 'yes':
        print("\nPrediction: YES")
        print("Customer is likely to respond to the marketing campaign.")
    else:
        print("\nPrediction: NO")
        print("Customer is unlikely to respond to the marketing campaign.")

    print("====================================")

except:
    print("\nInvalid input entered.")
import pickle

with open("customer_response_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("feature_names.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY")
print("✓ customer_response_model.pkl")
print("✓ feature_names.pkl")
print("✓ label_encoders.pkl")
print("====================================")