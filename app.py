from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
with open("customer_response_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

# Fertilizer-like descriptions for prediction
response_info = {
    "yes": "Customer is likely to respond positively to the marketing campaign.",
    "no": "Customer is unlikely to respond to the marketing campaign."
}


@app.route("/")
def home():
    return render_template(
        "index.html",
        jobs=label_encoders["job"].classes_,
        marital_status=label_encoders["marital"].classes_,
        education_levels=label_encoders["education"].classes_,
    )


@app.route("/predict", methods=["POST"])
def predict():

    customer_name = request.form["customer_name"]

    age = int(request.form["age"])
    job = request.form["job"]
    marital = request.form["marital"]
    education = request.form["education"]
    balance = float(request.form["balance"])
    housing = request.form["housing"]
    loan = request.form["loan"]

    # Default values (same as your Colab)
    default = "no"
    contact = "cellular"
    day = 15
    month = "may"
    duration = 300
    campaign = 1
    pdays = -1
    previous = 0
    poutcome = "unknown"

    user_data = pd.DataFrame({

        "age": [age],

        "job": [
            label_encoders["job"].transform([job])[0]
        ],

        "marital": [
            label_encoders["marital"].transform([marital])[0]
        ],

        "education": [
            label_encoders["education"].transform([education])[0]
        ],

        "default": [
            label_encoders["default"].transform([default])[0]
        ],

        "balance": [balance],

        "housing": [
            label_encoders["housing"].transform([housing])[0]
        ],

        "loan": [
            label_encoders["loan"].transform([loan])[0]
        ],

        "contact": [
            label_encoders["contact"].transform([contact])[0]
        ],

        "day": [day],

        "month": [
            label_encoders["month"].transform([month])[0]
        ],

        "duration": [duration],

        "campaign": [campaign],

        "pdays": [pdays],

        "previous": [previous],

        "poutcome": [
            label_encoders["poutcome"].transform([poutcome])[0]
        ]
    })

    prediction = model.predict(user_data)

    result = label_encoders["deposit"].inverse_transform(prediction)[0]

    description = response_info[result]

    return render_template(
        "index.html",
        jobs=label_encoders["job"].classes_,
        marital_status=label_encoders["marital"].classes_,
        education_levels=label_encoders["education"].classes_,
        customer_name=customer_name,
        prediction=result.upper(),
        description=description
    )


if __name__ == "__main__":
    app.run(debug=True)