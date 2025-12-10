from flask import Flask, request, render_template
import pickle
import pandas as pd

app = Flask(__name__)

# Load pipeline model
with open("car_price_model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # get inputs from HTML form
        year = int(request.form["year"])
        km_driven = float(request.form["km_driven"])
        mileage = float(request.form["mileage"])
        engine = float(request.form["engine"])
        max_power = float(request.form["max_power"])
        seats = float(request.form["seats"])
        fuel = request.form["fuel"]
        seller_type = request.form["seller_type"]
        transmission = request.form["transmission"]
        owner = request.form["owner"]
        brand = request.form["brand"]

        # convert year → car_age
        car_age = 2025 - year

        # Build DataFrame (same columns used during training)
        input_df = pd.DataFrame([{
            "km_driven": km_driven,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
            "car_age": car_age,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "brand": brand
        }])

        # Make prediction
        pred = model.predict(input_df)[0]

        # Format rupee price
        rupee_price = f"₹{pred:,.2f}"

        # Convert to USD (approx 1 USD = 83 INR)
        usd_value = pred / 83
        usd_price = f"${usd_value:,.2f}"

        # Combined output
        display_text = (
            f"Predicted Price: {rupee_price} (INR)<br>"
            f"≈ {usd_price} USD"
        )

        return render_template("index.html", predicted_text=display_text)

    except Exception as e:
        # show error in browser for debugging
        return render_template("index.html", predicted_text=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
