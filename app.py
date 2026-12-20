# =============================================================================
# FILE: app.py
# PURPOSE: This is the main server file. It starts Flask, registers all the
#          URL routes (pages), and connects the UI to the prediction logic.
#
# THINK OF IT AS: The reception desk of the application.
#   - It receives requests from the browser (doctor fills the form)
#   - It passes the data to predict.py (the doctor/AI logic)
#   - It sends the result back to the browser
#   - It also talks to database.py to save every patient record
#
# HOW TO RUN:
#   In your VS Code terminal, type:  python app.py
#   Then open Chrome and go to:     http://localhost:5000
# =============================================================================

import os
import sys
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# We import our own files — predict.py and database.py
from predict import load_pipeline, predict_patient
from database import init_db, save_prediction, get_all_predictions, get_prediction

# ---- Detect PyInstaller bundle vs normal Python ----
# When running as a compiled EXE, files are in sys._MEIPASS
# When running as a Python script, files are in the script's directory
BASE_DIR = os.environ.get('GDM_BASE_DIR', os.path.dirname(os.path.abspath(__file__)))

# ---- Create the Flask app ----
# Point Flask to templates and static folders using the detected base path
app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'templates'),
            static_folder=os.path.join(BASE_DIR, 'static'))
CORS(app)  # Allows the browser to communicate with this server

# ---- Load the ML model once at startup ----
# We load it here — NOT inside the prediction function —
# because loading takes ~3 seconds. We do it once and keep it in memory.
print("=" * 50)
print("  Starting GDM Clinic System ...")
print("=" * 50)

pipeline = load_pipeline()  # This calls the function in predict.py

# ---- Set up the patient records database ----
init_db()  # Creates the SQLite database file if it doesn't exist yet

print("=" * 50)
print("  System ready!")
print("  Open your browser: http://localhost:5000")
print("=" * 50)


# =============================================================================
# ROUTES — These are the URLs your app responds to
# =============================================================================

@app.route('/')
def home():
    """
    The main page. When a doctor opens http://localhost:5000,
    Flask serves the index.html template from the /templates folder.
    """
    return render_template('index.html')


@app.route('/history')
def history():
    """
    The patient history page. Shows all past predictions from the database.
    """
    records = get_all_predictions()
    return render_template('history.html', records=records)

@app.route('/dashboard')
def dashboard():
    """
    The dashboard page. Shows model comparisons and analytics.
    """
    records = get_all_predictions()
    
    # Calculate some basic analytics for the dashboard
    total_assessments = len(records)
    high_risk_cases = sum(1 for r in records if r.get('risk_level') == 'high')
    moderate_risk_cases = sum(1 for r in records if r.get('risk_level') == 'moderate')
    low_risk_cases = sum(1 for r in records if r.get('risk_level') == 'low')
    
    analytics = {
        'total': total_assessments,
        'high_risk': high_risk_cases,
        'moderate_risk': moderate_risk_cases,
        'low_risk': low_risk_cases
    }
    
    return render_template('dashboard.html', analytics=analytics)

@app.route('/report/<int:record_id>')
def report(record_id):
    """
    The PDF-friendly patient report page.
    """
    record = get_prediction(record_id)
        
    if not record:
        return "Record not found", 404
        
    return render_template('report.html', record=record)


@app.route('/predict', methods=['POST'])
def predict():
    """
    The prediction API endpoint. This is NOT a page you visit —
    it's called automatically by the JavaScript in index.html when
    the doctor clicks "Calculate GDM Risk".

    Flow:
      1. Browser sends patient data as JSON to this URL
      2. We call predict_patient() from predict.py
      3. We save the result to the database via database.py
      4. We send the result back to the browser as JSON
    """
    try:
        # Get the JSON data sent by the browser's JavaScript
        data = request.get_json()

        # Run through the ML pipeline (all logic is in predict.py)
        result = predict_patient(data, pipeline)

        if 'error' in result:
            return jsonify(result), 400

        # Save to database (patient name is optional — from the form)
        patient_name = data.get('patient_name', 'Anonymous')
        save_prediction(patient_name, data, result)

        return jsonify(result)

    except Exception as e:
        # If anything goes wrong, send back a clear error message
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """
    A quick check endpoint. Visit http://localhost:5000/health
    to confirm the server and model are loaded correctly.
    """
    return jsonify({
        'status': 'running',
        'model_loaded': pipeline is not None
    })


# =============================================================================
# START THE SERVER
# host='0.0.0.0' means other computers on the same WiFi can also access it.
# port=5000 is the default Flask port.
# debug=False is important for clinic use — debug=True auto-restarts on code
# changes, which could disrupt a running session mid-consultation.
# =============================================================================

if __name__ == '__main__':
    # Print the local network IP so you know what to share with other computers
    try:
        import socket
        ip = socket.gethostbyname(socket.gethostname())
        print(f"\n  Other devices on same WiFi: http://{ip}:5000\n")
    except Exception:
        pass

    app.run(host='0.0.0.0', port=5000, debug=True)
