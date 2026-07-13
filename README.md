import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# FILE SYSTEM INITIALIZATION
# ==========================================
os.makedirs('templates', exist_ok=True)
os.makedirs('static', exist_ok=True)

# Write HTML Template Programmatically
html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OptiCrop Optimization Dashboard</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>
    <div class="app-card">
        <header class="app-header">
            <h1>OptiCrop Engine</h1>
            <p>Smart Agricultural Production Optimization Framework</p>
        </header>
        <form action="/predict" method="POST" class="grid-form">
            <div class="input-group"><label for="N">Nitrogen (N)</label><input type="number" step="any" name="N" id="N" required placeholder="e.g., 90"></div>
            <div class="input-group"><label for="P">Phosphorus (P)</label><input type="number" step="any" name="P" id="P" required placeholder="e.g., 42"></div>
            <div class="input-group"><label for="K">Potassium (K)</label><input type="number" step="any" name="K" id="K" required placeholder="e.g., 43"></div>
            <div class="input-group"><label for="temperature">Temperature (°C)</label><input type="number" step="any" name="temperature" id="temperature" required placeholder="e.g., 20.8"></div>
            <div class="input-group"><label for="humidity">Humidity (%)</label><input type="number" step="any" name="humidity" id="humidity" required placeholder="e.g., 82.1"></div>
            <div class="input-group"><label for="ph">Soil pH Level</label><input type="number" step="any" name="ph" id="ph" required placeholder="e.g., 6.5"></div>
            <div class="input-group full-width"><label for="rainfall">Rainfall (mm)</label><input type="number" step="any" name="rainfall" id="rainfall" required placeholder="e.g., 202.9"></div>
            <button type="submit" class="submit-btn">Run Machine Learning Engine</button>
        </form>
        {% if prediction_text %}
            <div class="response-box"><p>{{ prediction_text }}</p></div>
        {% endif %}
    </div>
</body>
</html>"""

with open('templates/index.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

# Write CSS Presentation Styles Programmatically
css_content = """body { background-color: #f0f4f1; font-family: system-ui; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 20px; }
.app-card { background: #ffffff; max-width: 600px; width: 100%; padding: 40px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.05); }
.app-header h1 { margin: 0 0 5px 0; color: #1e3a2f; font-size: 28px; }
.app-header p { margin: 0 0 30px 0; color: #6b7280; font-size: 14px; }
.grid-form { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.input-group { display: flex; flex-direction: column; }
.full-width { grid-column: span 2; }
.input-group label { font-size: 13px; font-weight: 600; color: #374151; margin-bottom: 6px; }
.input-group input { padding: 10px 14px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 15px; outline: none; }
.input-group input:focus { border-color: #10b981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.1); }
.submit-btn { grid-column: span 2; background-color: #10b981; color: white; border: none; padding: 14px; font-size: 16px; font-weight: 600; border-radius: 6px; cursor: pointer; margin-top: 10px; }
.submit-btn:hover { background-color: #059669; }
.response-box { margin-top: 30px; padding: 15px; background-color: #ecfdf5; border-left: 4px solid #10b981; border-radius: 4px; color: #065f46; font-weight: 600; text-align: center; }"""

with open('static/style.css', 'w', encoding='utf-8') as f:
    f.write(css_content)

# ==========================================
# DATA GENERATION & MACHINE LEARNING PIPELINE
# ==========================================
csv_filename = 'Crop_recommendation.csv'
model_filename = 'opticrop_model.pkl'

if not os.path.exists(csv_filename):
    print("[Pipeline] Generating synthetic crop database...")
    np.random.seed(42)
    n_samples = 2200
    crops = ['rice', 'maize', 'chickpea', 'cotton', 'coconut', 'coffee', 'apple']
    data = {
        'N': np.random.randint(0, 140, size=n_samples),
        'P': np.random.randint(5, 145, size=n_samples),
        'K': np.random.randint(5, 205, size=n_samples),
        'temperature': np.random.uniform(8.0, 43.0, size=n_samples),
        'humidity': np.random.uniform(14.0, 100.0, size=n_samples),
        'ph': np.random.uniform(3.5, 9.9, size=n_samples),
        'rainfall': np.random.uniform(20.0, 300.0, size=n_samples),
        'label': np.random.choice(crops, size=n_samples)
    }
    pd.DataFrame(data).to_csv(csv_filename, index=False)

if not os.path.exists(model_filename):
    print("[Pipeline] Training Random Forest optimization model...")
    df = pd.read_csv(csv_filename)
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    print(f"[Pipeline] Engine Matrix Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    joblib.dump(model, model_filename)
else:
    print("[Pipeline] Loading pre-trained operational parameters...")
    model = joblib.load(model_filename)

# ==========================================
# FLASK FLUID WEB ENGINE
# ==========================================
app = Flask(__name__)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', prediction_text=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['N']),
            float(request.form['P']),
            float(request.form['K']),
            float(request.form['temperature']),
            float(request.form['humidity']),
            float(request.form['ph']),
            float(request.form['rainfall'])
        ]
        prediction = model.predict(np.array([features]))
        return render_template('index.html', prediction_text=f"Recommended Optimization Strategy: Plant {prediction[0].upper()}")
    except Exception as e:
        return render_template('index.html', prediction_text=f"Execution Fault: {str(e)}")

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
