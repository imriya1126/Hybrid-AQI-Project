from flask import Flask, render_template, request
import joblib
import sqlite3
from datetime import datetime
import os
import matplotlib.pyplot as plt

# Create required folders automatically
os.makedirs("database", exist_ok=True)
os.makedirs("static/graphs", exist_ok=True)

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/hybrid_model.pkl")


# ---------------------------
# INIT DATABASE
# ---------------------------
def init_db():
    conn = sqlite3.connect("database/aqi.db")
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pm25 REAL,
            pm10 REAL,
            no2 REAL,
            so2 REAL,
            co REAL,
            o3 REAL,
            temperature REAL,
            humidity REAL,
            aqi REAL,
            category TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()


# ---------------------------
# GENERATE AQI GRAPH
# ---------------------------
def generate_graph():

    conn = sqlite3.connect("database/aqi.db")
    c = conn.cursor()

    c.execute("SELECT id, aqi FROM predictions ORDER BY id")
    data = c.fetchall()

    conn.close()

    if len(data) == 0:
        return

    ids = [row[0] for row in data]
    aqi = [row[1] for row in data]

    plt.figure(figsize=(8,4))
    plt.plot(ids, aqi, marker='o', linewidth=2)

    plt.title("AQI Prediction Trend")
    plt.xlabel("Prediction Number")
    plt.ylabel("AQI")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("static/graphs/aqi_graph.png")
    plt.close()


# ---------------------------
# HOME PAGE
# ---------------------------
@app.route('/')
def home():

    conn = sqlite3.connect("database/aqi.db")
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM predictions")
    total = c.fetchone()[0]

    c.execute("SELECT AVG(aqi) FROM predictions")
    avg = c.fetchone()[0]
    avg = round(avg, 2) if avg else 0

    c.execute("SELECT aqi FROM predictions ORDER BY id DESC LIMIT 1")
    latest = c.fetchone()
    latest = latest[0] if latest else 0

    c.execute("SELECT MIN(aqi) FROM predictions")
    best = c.fetchone()[0]
    best = round(best, 2) if best else 0

    c.execute("SELECT MAX(aqi) FROM predictions")
    worst = c.fetchone()[0]
    worst = round(worst, 2) if worst else 0

    conn.close()

    return render_template(
        "index.html",
        total=total,
        avg=avg,
        latest=latest,
        best=best,
        worst=worst
    )


# ---------------------------
# PREDICT AQI
# ---------------------------
@app.route('/predict', methods=['POST'])
def predict():

    values = [[
        float(request.form['pm25']),
        float(request.form['pm10']),
        float(request.form['no2']),
        float(request.form['so2']),
        float(request.form['co']),
        float(request.form['o3']),
        float(request.form['temperature']),
        float(request.form['humidity'])
    ]]

    prediction = round(model.predict(values)[0], 2)

    if prediction <= 50:
        category = "Good 🟢"
        recommendation = "Air quality is excellent. Enjoy outdoor activities."

    elif prediction <= 100:
        category = "Satisfactory 🟡"
        recommendation = "Air quality is acceptable. Normal outdoor activities are safe."

    elif prediction <= 200:
        category = "Moderate 🟠"
        recommendation = "Sensitive people should reduce prolonged outdoor activities."

    elif prediction <= 300:
        category = "Poor 🔴"
        recommendation = "Wear a mask outdoors and avoid heavy exercise."

    elif prediction <= 400:
        category = "Very Poor 🟣"
        recommendation = "Stay indoors if possible. Keep windows closed."

    else:
        category = "Severe ⚫"
        recommendation = "Avoid going outside. Wear an N95 mask if you must go out."

    conn = sqlite3.connect("database/aqi.db")
    c = conn.cursor()

    c.execute("""
        INSERT INTO predictions
        (pm25, pm10, no2, so2, co, o3, temperature, humidity, aqi, category, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        values[0][0],
        values[0][1],
        values[0][2],
        values[0][3],
        values[0][4],
        values[0][5],
        values[0][6],
        values[0][7],
        prediction,
        category,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    # Generate graph after every prediction
    generate_graph()

    return render_template(
        "result.html",
        prediction=prediction,
        category=category,
        recommendation=recommendation
    )


# ---------------------------
# HISTORY PAGE
# ---------------------------
@app.route('/history')
def history():

    # Always generate latest graph
    generate_graph()

    conn = sqlite3.connect("database/aqi.db")
    c = conn.cursor()

    c.execute("SELECT * FROM predictions ORDER BY id DESC")
    data = c.fetchall()

    conn.close()

    return render_template("history.html", data=data)


# ---------------------------
# RUN APP
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)