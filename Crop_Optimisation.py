import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# CREATE REQUIRED FOLDERS
# ==========================================
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

# ==========================================
# HTML TEMPLATE
# ==========================================
html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,
initial-scale=1.0">
<title>Crop Recommendation System</title>
<link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>
<div class="container">
<h1>Crop Recommendation System</h1>
<form action="/predict" method="POST">
<label>Nitrogen</label>
<input type="number" step="any" name="N" required>
<label>Phosphorus</label>
<input type="number" step="any" name="P" required>
<label>Potassium</label>
<input type="number" step="any" name="K" required>
<label>Temperature (°C)</label>
<input type="number" step="any" name="temperature" required>
<label>Humidity (%)</label>
<input type="number" step="any" name="humidity" required>
<label>Soil pH</label>
<input type="number" step="any" name="ph" required>
<label>Rainfall (mm)</label>
<input type="number" step="any" name="rainfall" required>
<button type="submit">Predict Crop</button>
</form>
{% if prediction_text %}
<div class="result">
{{ prediction_text }}
</div>
{% endif %}
</div>
</body>
</html>
"""
with open("templates/index.html", "w", encoding="utf-8") as f:
    f.write(html_content)

# ==========================================
# CSS
# ==========================================
css_content = """
body{
font-family:Arial,sans-serif;
background:#f2f2f2;
display:flex;
justify-content:center;
align-items:center;
height:100vh;
}
.container{
width:450px;
background:white;
padding:25px;
border-radius:10px;
box-shadow:0 0 10px rgba(0,0,0,.2);
}
h1{
text-align:center;
color:green;
}
label{
display:block;
margin-top:10px;
font-weight:bold;
}
input{
width:100%;
padding:8px;
margin-top:5px;
}
button{
width:100%;
padding:12px;
margin-top:20px;
background:green;
color:white;
border:none;
cursor:pointer;
font-size:16px;
}
button:hover{
background:#006400;
}
.result{
margin-top:20px;
padding:10px;
background:#e8ffe8;
text-align:center;
font-weight:bold;
}
"""
with open("static/style.css", "w", encoding="utf-8") as f:
    f.write(css_content)

# ==========================================
# DATASET
# ==========================================
csv_filename = "Crop_recommendation.csv"
model_filename = "crop_model.pkl"

if not os.path.exists(csv_filename):
    np.random.seed(42)
    crops = [
        "rice",
        "maize",
        "chickpea",
        "cotton",
        "coconut",
        "coffee",
        "apple"
    ]
    df = pd.DataFrame({
        "N": np.random.randint(0,140,2200),
        "P": np.random.randint(5,145,2200),
        "K": np.random.randint(5,205,2200),
        "temperature": np.random.uniform(8,43,2200),
        "humidity": np.random.uniform(14,100,2200),
        "ph": np.random.uniform(3.5,9.5,2200),
        "rainfall": np.random.uniform(20,300,2200),
        "label": np.random.choice(crops,2200)
    })
    df.to_csv(csv_filename,index=False)

# ==========================================
# MODEL
# ==========================================
if not os.path.exists(model_filename):
    df = pd.read_csv(csv_filename)
    X = df[[
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall"
    ]]
    y = df["label"]
    X_train,X_test,y_train,y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train,y_train)
    prediction = model.predict(X_test)
    print("Accuracy :",accuracy_score(y_test,prediction))
    joblib.dump(model,model_filename)
else:
    model = joblib.load(model_filename)

# ==========================================
# FLASK
# ==========================================
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    try:
        features = [[
            float(request.form["N"]),
            float(request.form["P"]),
            float(request.form["K"]),
            float(request.form["temperature"]),
            float(request.form["humidity"]),
            float(request.form["ph"]),
            float(request.form["rainfall"])
        ]]
        result = model.predict(features)[0]
        return render_template(
            "index.html",
            prediction_text="Recommended Crop : " + result.upper()
        )
    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=str(e)
        )

if __name__ == "__main__":
    app.run(debug=True)