# ============================
# FLASK BACKEND
# ============================

from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained ML model
with open("sales_model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        price = float(request.form["price"])
        review_score = float(request.form["review_score"])
        review_count = int(request.form["review_count"])

        monthly_sales = []
        for i in range(1, 13):
            monthly_sales.append(int(request.form[f"month{i}"]))

        total_sales = sum(monthly_sales)

        user_input = np.array([[price, review_score, review_count, total_sales]])
        prediction = int(model.predict(user_input)[0])

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
