from app.database import db
from app.routes import analysis
from app.services import file_handler


def test_analyze_saves_prediction_to_database(
    client, test_environment, monkeypatch
):
    file_handler.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    filename = "test_vibration.csv"
    (file_handler.STORAGE_DIR / filename).write_text(
        "time,vibration\n0,0.1\n0.0000833333,0.2\n"
    )

    fake_result = {
        "predicted_fault": "inner_race",
        "confidence": 0.91,
        "fault_distribution": {"inner_race": 100.0},
        "total_windows": 3,
        "top_features": [
            {"feature": "peak", "importance": 0.0594},
            {"feature": "variance", "importance": 0.0548},
        ],
        "anomaly_count": 1,
        "anomaly_rate": 33.33,
        "average_anomaly_score": -0.12,
        "maintenance_recommendation": {
            "fault_type": "inner_race",
            "severity": "High",
            "action": "Inspect the bearing inner race.",
            "checks": ["Check for wear."],
        },
        "disclaimer": "Model output, not a confirmed diagnosis.",
    }

    def fake_predict(csv_path):
        assert csv_path.endswith(filename)
        return fake_result

    monkeypatch.setattr(analysis, "predict_csv", fake_predict)

    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-001",
            "stored_filename": filename,
        },
    )

    assert response.status_code == 200
    body = response.json()

    assert body["predicted_fault"] == "inner_race"
    assert body["analysis_id"] > 0
    assert body["windows_analyzed"] == 3
    assert body["average_confidence"] == 0.91
    assert body["top_features"] == fake_result["top_features"]

    saved = db.get_analysis(body["analysis_id"])
    assert saved is not None
    assert saved["machine_id"] == "MACHINE-001"
    assert saved["predicted_fault"] == "inner_race"
    assert saved["windows_analyzed"] == 3
    assert saved["top_features"] == fake_result["top_features"]

    history = db.get_history(machine_id="MACHINE-001")
    assert history[0]["top_features"] == fake_result["top_features"]


def test_analyze_preserves_uncertain_prediction(
    client, test_environment, monkeypatch
):
    file_handler.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    filename = "uncertain.csv"
    (file_handler.STORAGE_DIR / filename).write_text(
        "time,vibration\n0,0.1\n0.0000833333,0.2\n"
    )

    fake_result = {
        "predicted_fault": "uncertain",
        "confidence": None,
        "fault_distribution": {
            "inner_race": 50.0,
            "ball": 50.0,
        },
        "total_windows": 2,
        "anomaly_count": 1,
        "anomaly_rate": 50.0,
        "average_anomaly_score": -0.1,
        "maintenance_recommendation": {
            "fault_type": "uncertain",
            "severity": "Unknown",
            "action": "Review the signal.",
            "checks": ["Do not rely on this prediction alone."],
        },
        "disclaimer": "Model output, not a confirmed diagnosis.",
    }

    monkeypatch.setattr(
        analysis, "predict_csv", lambda csv_path: fake_result
    )

    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-002",
            "stored_filename": filename,
        },
    )

    assert response.status_code == 200
    assert response.json()["predicted_fault"] == "uncertain"
    assert response.json()["average_confidence"] is None


def test_analyze_rejects_missing_file(client, test_environment):
    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-003",
            "stored_filename": "missing.csv",
        },
    )

    assert response.status_code == 404


def test_analyze_rejects_path_traversal(client, test_environment):
    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-004",
            "stored_filename": "../outside.csv",
        },
    )

    assert response.status_code == 400


def test_analyze_rejects_unsupported_sampling_rate(
    client, test_environment, monkeypatch
):
    filename = "unsupported_rate.csv"
    file_handler.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    (file_handler.STORAGE_DIR / filename).write_text(
        "time,vibration\n0,0.1\n0.0000226757,0.2\n"
    )

    def reject_sampling_rate(csv_path):
        raise ValueError(
            "Unsupported sampling rate: 44100 Hz. "
            "Currently supported: 12000 Hz and 48000 Hz."
        )

    monkeypatch.setattr(analysis, "predict_csv", reject_sampling_rate)

    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-44100",
            "stored_filename": filename,
        },
    )

    assert response.status_code == 422
    assert "Unsupported sampling rate" in response.json()["detail"]
    assert db.get_history(machine_id="MACHINE-44100") == []


def test_analyze_rejects_short_signal(
    client, test_environment, monkeypatch
):
    filename = "short_signal.csv"
    file_handler.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    (file_handler.STORAGE_DIR / filename).write_text(
        "time,vibration\n0,0.1\n0.0000833333,0.2\n"
    )

    def reject_short_signal(csv_path):
        raise ValueError(
            "Signal is too short after resampling: 1024 samples at "
            "12000 Hz. At least 2048 samples are required."
        )

    monkeypatch.setattr(analysis, "predict_csv", reject_short_signal)

    response = client.post(
        "/api/analyze",
        json={
            "machine_id": "MACHINE-SHORT",
            "stored_filename": filename,
        },
    )

    assert response.status_code == 422
    assert "Signal is too short" in response.json()["detail"]
    assert db.get_history(machine_id="MACHINE-SHORT") == []
