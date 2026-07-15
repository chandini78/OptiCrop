from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/", methods=["GET","POST"])
def home():

    crop = ""

    if request.method == "POST":

        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        prediction = model.predict([[N,P,K,temperature,humidity,ph,rainfall]])

        crop = prediction[0]

    return render_template("index.html", crop=crop)

if __name__ == "__main__":
    app.run(debug=True)