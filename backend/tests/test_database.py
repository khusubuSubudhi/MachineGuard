from app.database.db import (
    save_analysis,
    get_history,
    get_analysis,
    delete_analysis
)


def sample_analysis():
    return {
        "machine_id": "TEST_MACHINE_01",
        "filename": "test_vibration.csv",
        "status": "completed",
        "predicted_fault": "inner_race",
        "fault_distribution": {
            "inner_race": 80.0,
            "outer_race": 20.0
        },
        "average_confidence": 0.95,
        "anomaly_rate": 0.25,
        "mean_anomaly_score": 0.12,
        "windows_analyzed": 20,
        "top_features": [
            {"feature": "peak", "importance": 0.0594},
            {"feature": "variance", "importance": 0.0548},
        ],
        "maintenance_recommendation": {
            "action": "Inspect bearing",
            "priority": "high"
        }
    }


def test_save_analysis(test_environment):
    analysis_id = save_analysis(sample_analysis())

    assert analysis_id is not None
    assert analysis_id > 0


def test_get_analysis(test_environment):
    analysis_id = save_analysis(sample_analysis())

    record = get_analysis(analysis_id)

    assert record is not None
    assert record["predicted_fault"] == "inner_race"
    assert record["fault_distribution"]["inner_race"] == 80.0
    assert record["maintenance_recommendation"]["priority"] == "high"
    assert record["top_features"] == sample_analysis()["top_features"]


def test_get_analysis_not_found(test_environment):
    assert get_analysis(999999) is None


def test_history_filtering(test_environment):
    first = sample_analysis()
    second = sample_analysis()

    second["machine_id"] = "TEST_MACHINE_02"

    save_analysis(first)
    save_analysis(second)

    results = get_history(
        machine_id="TEST_MACHINE_01",
        limit=10
    )

    assert len(results) == 1
    assert results[0]["machine_id"] == "TEST_MACHINE_01"
    assert results[0]["top_features"] == first["top_features"]


def test_get_all_history(test_environment):
    save_analysis(sample_analysis())
    save_analysis(sample_analysis())

    results = get_history(limit=100)

    assert len(results) == 2


def test_delete_analysis(test_environment):
    analysis_id = save_analysis(sample_analysis())

    deleted = delete_analysis(analysis_id)

    assert deleted is True
    assert get_analysis(analysis_id) is None


def test_delete_nonexistent_analysis(test_environment):
    deleted = delete_analysis(999999)

    assert deleted is False
