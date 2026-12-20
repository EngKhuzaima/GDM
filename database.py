# =============================================================================
# FILE: database.py
# PURPOSE: Saves every patient prediction to a local SQLite database file.
#
# THINK OF IT AS: The clinic's filing cabinet.
#   Every time a doctor runs a prediction, a record is saved automatically.
#   This gives you a complete audit trail and lets you review history.
#
# SQLite is a database that lives in a single file (patients.db) on your
# laptop. It requires NO setup, NO server, NO password. It just works.
#
# THREE FUNCTIONS:
#   init_db()              — creates the database file and table on first run
#   save_prediction()      — saves one patient's data and result
#   get_all_predictions()  — retrieves all saved records for the history page
# =============================================================================

import os
import sqlite3
import json
from datetime import datetime

# The database file will be saved next to the EXE (or in the script's folder)
DB_DIR = os.environ.get('GDM_DB_DIR', os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(DB_DIR, 'patients.db')


def init_db():
    """
    Creates the SQLite database and the predictions table if they don't
    already exist. Safe to call multiple times — it only creates if missing.

    The table stores:
      id           — auto-incrementing row number
      patient_name — optional name entered by the doctor
      timestamp    — date and time of prediction
      inputs_json  — all 15 clinical values as a JSON string
      probability  — final GDM probability percentage
      risk_level   — 'low', 'moderate', or 'high'
      risk_label   — human-readable label
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT    DEFAULT 'Anonymous',
            timestamp    TEXT    NOT NULL,
            inputs_json  TEXT    NOT NULL,
            probability  REAL    NOT NULL,
            risk_level   TEXT    NOT NULL,
            risk_label   TEXT    NOT NULL
        )
    ''')

    conn.commit()
    conn.close()
    print(f"Database ready: {DB_PATH}")


def save_prediction(patient_name, inputs, result):
    """
    Saves one prediction to the database.

    Parameters
    ----------
    patient_name : str  — optional patient name from the form
    inputs       : dict — the raw form data (all 15 clinical values)
    result       : dict — the prediction result from predict.py
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Store the timestamp in a human-readable format
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Store the raw input values as a JSON string
    # (so we can display them later on the history page)
    inputs_json = json.dumps(inputs)

    cursor.execute('''
        INSERT INTO predictions
        (patient_name, timestamp, inputs_json, probability, risk_level, risk_label)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        patient_name or 'Anonymous',
        timestamp,
        inputs_json,
        result.get('probability', 0),
        result.get('risk_level', ''),
        result.get('risk_label', ''),
    ))

    conn.commit()
    conn.close()


def get_all_predictions():
    """
    Retrieves all saved predictions from the database, most recent first.
    Returns a list of dicts — one per patient record.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # Makes rows accessible by column name

    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, patient_name, timestamp, probability, risk_level, risk_label
        FROM predictions
        ORDER BY id DESC
    ''')

    rows = cursor.fetchall()
    conn.close()

    # Convert to a plain list of dicts so Flask can pass them to HTML templates
    return [dict(row) for row in rows]

def get_prediction(record_id):
    """
    Retrieves a single prediction record by ID, including the parsed inputs.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT *
        FROM predictions
        WHERE id = ?
    ''', (record_id,))
    
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
        
    record = dict(row)
    # Parse the inputs_json string back into a dictionary
    try:
        inputs = json.loads(record['inputs_json'])
        # Merge the inputs into the record dictionary for easy access in templates
        record.update(inputs)
    except json.JSONDecodeError:
        pass
        
    return record
