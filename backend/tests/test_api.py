import pytest


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_history_empty(client):
    response = client.get("/api/history")

    assert response.status_code == 200
    assert response.json() == {
        "total": 0,
        "history": []
    }


def test_valid_csv_upload(client):
    csv_content = (
        "time,vibration\n"
        "0.00,0.12\n"
        "0.01,0.15\n"
        "0.02,0.18\n"
    )

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "test.csv",
                csv_content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "test.csv"
    assert data["validation"]["row_count"] == 3
    assert data["validation"]["columns"] == [
        "time",
        "vibration"
    ]

    assert data["storage"].endswith(".csv")


@pytest.mark.parametrize(
    "filename,content,expected_error",
    [
        (
            "empty.csv",
            "",
            "Uploaded file is empty"
        ),
        (
            "missing.csv",
            "time,vibration\n0.0,0.1\n0.1,\n",
            "CSV contains missing values"
        ),
        (
            "invalid.csv",
            "time,vibration\n0.0,0.1\n0.1,hello\n",
            "Non-numeric value"
        ),
        (
            "inconsistent.csv",
            "time,vibration\n0.0,0.1,extra\n0.1,0.2\n",
            "inconsistent column counts"
        ),
        (
            "duplicate.csv",
            "time,time\n0.0,0.1\n0.1,0.2\n",
            "duplicate column names"
        ),
    ]
)
def test_invalid_csv_upload(
    client,
    filename,
    content,
    expected_error
):
    response = client.post(
        "/api/upload",
        files={
            "file": (
                filename,
                content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 400
    assert expected_error in response.json()["detail"]


def test_invalid_file_extension(client):
    response = client.post(
        "/api/upload",
        files={
            "file": (
                "test.txt",
                "some text",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert "Only CSV" in response.json()["detail"]


def test_upload_too_large(client):
    content = b"x" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/api/upload",
        files={
            "file": (
                "large.csv",
                content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 413
    assert "10 MB" in response.json()["detail"]


def test_analysis_not_found(client):
    response = client.get("/api/history/999999")

    assert response.status_code == 404


def test_delete_analysis_not_found(client):
    response = client.delete("/api/history/999999")

    assert response.status_code == 404


def test_openapi_document(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/api/upload" in paths
    assert "/api/history" in paths
    assert "/api/history/{analysis_id}" in paths


def test_csv_requires_time_and_vibration_columns(client):
    content = "x,y\n1,2\n3,4\n"

    response = client.post(
        "/api/upload",
        files={"file": ("wrong_columns.csv", content, "text/csv")}
    )

    assert response.status_code == 400
    assert "time" in response.json()["detail"]


def test_csv_rejects_decreasing_timestamps(client):
    content = (
        "time,vibration\n"
        "0.0,0.12\n"
        "0.2,0.15\n"
        "0.1,0.18\n"
    )

    response = client.post(
        "/api/upload",
        files={"file": ("decreasing.csv", content, "text/csv")}
    )

    assert response.status_code == 400
    assert "strictly increasing" in response.json()["detail"]


def test_csv_rejects_negative_timestamp(client):
    content = (
        "time,vibration\n"
        "-0.1,0.12\n"
        "0.1,0.15\n"
    )

    response = client.post(
        "/api/upload",
        files={"file": ("negative.csv", content, "text/csv")}
    )

    assert response.status_code == 400
    assert "Negative timestamp" in response.json()["detail"]


def test_csv_rejects_nan(client):
    content = (
        "time,vibration\n"
        "0.0,0.12\n"
        "0.1,nan\n"
    )

    response = client.post(
        "/api/upload",
        files={"file": ("nan.csv", content, "text/csv")}
    )

    assert response.status_code == 400
    assert "Invalid numeric value" in response.json()["detail"]


def test_csv_accepts_additional_numeric_columns(client):
    content = (
        "time,vibration,temperature\n"
        "0.0,0.12,25.1\n"
        "0.1,0.15,25.2\n"
    )

    response = client.post(
        "/api/upload",
        files={"file": ("extra.csv", content, "text/csv")}
    )

    assert response.status_code == 200
    assert response.json()["validation"]["column_count"] == 3
