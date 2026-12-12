
import sqlite3
import json

from pathlib import Path


DB_PATH = Path(__file__).resolve().parents[2] / "machinaguard.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            machine_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            status TEXT,
            predicted_fault TEXT,
            fault_distribution TEXT,
            average_confidence REAL,
            anomaly_rate REAL,
            mean_anomaly_score REAL,
            windows_analyzed INTEGER,
            maintenance_recommendation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_analysis(data: dict):
    connection = get_connection()

    cursor = connection.execute("""
        INSERT INTO analyses (
            machine_id,
            filename,
            status,
            predicted_fault,
            fault_distribution,
            average_confidence,
            anomaly_rate,
            mean_anomaly_score,
            windows_analyzed,
            maintenance_recommendation
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["machine_id"],
        data["filename"],
        data["status"],
        data["predicted_fault"],
        json.dumps(data["fault_distribution"]),
        data["average_confidence"],
        data["anomaly_rate"],
        data["mean_anomaly_score"],
        data["windows_analyzed"],
        json.dumps(data["maintenance_recommendation"])
    ))

    connection.commit()
    analysis_id = cursor.lastrowid
    connection.close()

    return analysis_id


def get_history(machine_id=None, limit=50):
    connection = get_connection()

    if machine_id:
        rows = connection.execute("""
            SELECT * FROM analyses
            WHERE machine_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (machine_id, limit)).fetchall()
    else:
        rows = connection.execute("""
            SELECT * FROM analyses
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

    connection.close()

    results = []

    for row in rows:
        item = dict(row)
        item["fault_distribution"] = json.loads(
            item["fault_distribution"]
        )
        item["maintenance_recommendation"] = json.loads(
            item["maintenance_recommendation"]
        )
        results.append(item)


    return results


def get_analysis(analysis_id: int):
    connection = get_connection()

    row = connection.execute("""
        SELECT * FROM analyses
        WHERE id = ?
    """, (analysis_id,)).fetchone()

    connection.close()

    if row is None:
        return None

    result = dict(row)

    result["fault_distribution"] = json.loads(
        result["fault_distribution"]
    )

    result["maintenance_recommendation"] = json.loads(
        result["maintenance_recommendation"]
    )

    return result


def delete_analysis(analysis_id: int):
    connection = get_connection()

    cursor = connection.execute("""
        DELETE FROM analyses
        WHERE id = ?
    """, (analysis_id,))

    connection.commit()
    deleted = cursor.rowcount > 0

    connection.close()

    return deleted



def get_analysis(analysis_id: int):
    connection = get_connection()

    row = connection.execute("""
        SELECT * FROM analyses
        WHERE id = ?
    """, (analysis_id,)).fetchone()

    connection.close()

    if row is None:
        return None

    result = dict(row)

    result["fault_distribution"] = json.loads(
        result["fault_distribution"]
    )

    result["maintenance_recommendation"] = json.loads(
        result["maintenance_recommendation"]
    )

    return result


def delete_analysis(analysis_id: int):
    connection = get_connection()

    cursor = connection.execute("""
        DELETE FROM analyses
        WHERE id = ?
    """, (analysis_id,))

    connection.commit()
    deleted = cursor.rowcount > 0

    connection.close()

    return deleted
