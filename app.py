from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")


# 🏠 Home
@app.route('/')
def home():
    return render_template('home.html')


# 🔐 Login / Signup
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # For now, just redirect to form page on any submission
        return redirect(url_for('form'))
    return render_template('login.html')


# 📝 Form page
@app.route('/form')
def form():
    return render_template('form.html')


# 🔍 Prediction
@app.route('/predict', methods=['POST'])
def predict():
    precipitation = float(request.form['precipitation'])
    temp_max = float(request.form['temp_max'])
    temp_min = float(request.form['temp_min'])
    wind = float(request.form['wind'])

    sample = pd.DataFrame([[precipitation, temp_max, temp_min, wind]],
                          columns=['precipitation', 'temp_max', 'temp_min', 'wind'])

    prediction = model.predict(sample)

    if prediction[0] == 1:
        result = "Rain Expected"
        icon = "🌧️"
    else:
        result = "No Rain"
        icon = "☀️"

    return render_template('result.html',
                           prediction_text=result,
                           icon=icon)


if __name__ == "__main__":
    app.run(debug=True)