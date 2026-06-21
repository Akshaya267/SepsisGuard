from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

app = Flask(__name__)

# Load model
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully")
except:
    print("⚠️ Model not found, using dummy model")
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)

# Feature names
FEATURE_NAMES = ['age', 'heart_rate', 'temperature', 'bp', 'oxygen', 'wbc',
                 'shock_index', 'temp_flag', 'wbc_flag', 'oxy_flag', 
                 'age_risk', 'hr_risk']

def prepare_features(age, hr, temp, bp, oxy, wbc):
    shock_index = hr / bp if bp > 0 else 0
    temp_flag = 1 if temp > 38.0 else 0
    wbc_flag = 1 if (wbc > 12000 or wbc < 4000) else 0
    oxy_flag = 1 if oxy < 94 else 0
    age_risk = 2 if age > 65 else (1 if age > 40 else 0)
    hr_risk = 1 if (hr > 100 or hr < 60) else 0
    
    features = np.array([[age, hr, temp, bp, oxy, wbc,
                          shock_index, temp_flag, wbc_flag, oxy_flag,
                          age_risk, hr_risk]])
    return features

def calculate_qsofa(bp, rr=None, altered=False):
    score = 0
    if bp <= 100:
        score += 1
    if rr and rr >= 22:
        score += 1
    if altered:
        score += 1
    return score

def create_feature_importance_chart():
    try:
        importance = model.feature_importances_[:len(FEATURE_NAMES)]
        indices = np.argsort(importance)[-6:]
        
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#0f0f0f')
        ax.set_facecolor('#1a1a1a')
        
        features = [FEATURE_NAMES[i] for i in indices]
        colors = ['#00d4ff', '#7c3aed', '#ef4444', '#f59e0b', '#10b981', '#3b82f6']
        
        bars = ax.barh(features, importance[indices], color=colors[:len(indices)])
        ax.set_xlabel('Importance', color='white')
        ax.set_title('Feature Importance', color='white', fontweight='bold')
        ax.tick_params(colors='white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#333')
        ax.spines['left'].set_color('#333')
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f0f')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode()
    except:
        return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = float(request.form['age'])
        hr = float(request.form['hr'])
        temp = float(request.form['temp'])
        bp = float(request.form['bp'])
        oxy = float(request.form['oxy'])
        wbc = float(request.form['wbc'])
        rr = float(request.form['rr']) if request.form.get('rr') else None
        altered = request.form.get('altered_mentation') == 'on'
        
        # Prepare features
        features = prepare_features(age, hr, temp, bp, oxy, wbc)
        
        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        sepsis_prob = probabilities[1] * 100
        confidence = max(probabilities) * 100
        
        # Risk level
        if sepsis_prob >= 70:
            risk_level = "HIGH"
            risk_color = "#ef4444"
        elif sepsis_prob >= 40:
            risk_level = "MEDIUM"
            risk_color = "#f59e0b"
        else:
            risk_level = "LOW"
            risk_color = "#10b981"
        
        # qSOFA
        qsofa = calculate_qsofa(bp, rr, altered)
        
        # Alerts
        alerts = []
        if temp > 38.5:
            alerts.append({"type": "warning", "message": f"Fever: {temp}°C", "icon": "🌡️"})
        if bp < 90:
            alerts.append({"type": "critical", "message": f"Hypotension: {bp} mmHg", "icon": "📉"})
        if oxy < 94:
            alerts.append({"type": "warning", "message": f"Low SpO2: {oxy}%", "icon": "💨"})
        if hr > 120:
            alerts.append({"type": "warning", "message": f"Tachycardia: {hr} bpm", "icon": "💓"})
        
        # Recommendations
        recommendations = {
            "HIGH": ["🚨 Consider ICU admission", "Start broad-spectrum antibiotics", "Obtain blood cultures"],
            "MEDIUM": ["⚠️ Monitor closely", "Repeat vitals in 1 hour", "Consider infectious workup"],
            "LOW": ["✅ Routine monitoring", "Standard vital signs", "Patient education"]
        }
        advice = recommendations.get(risk_level, recommendations["LOW"])
        if qsofa >= 2:
            advice.insert(0, "⚠️ High qSOFA - Urgent review needed")
        
        result = {
            'prediction_text': "SEPSIS DETECTED" if prediction == 1 else "NO SEPSIS",
            'prediction_color': "#ef4444" if prediction == 1 else "#10b981",
            'probability': round(sepsis_prob, 1),
            'confidence': round(confidence, 1),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'qsofa': qsofa,
            'alerts': alerts,
            'advice': advice,
            'chart': create_feature_importance_chart(),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return render_template('index.html', result=result)
        
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)