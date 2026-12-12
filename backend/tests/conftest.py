import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.database import db
from app.services import file_handler


@pytest.fixture
def test_environment(tmp_path, monkeypatch):
    # Give every test its own temporary SQLite database.
    monkeypatch.setattr(
        db,
        "DB_PATH",
        tmp_path / "test_machinaguard.db"
    )

    # Keep test uploads separate from real project uploads.
    monkeypatch.setattr(
        file_handler,
        "STORAGE_DIR",
        tmp_path / "uploads"
    )

    db.init_db()

    return tmp_path


@pytest.fixture
def client(test_environment):
    with TestClient(app) as test_client:
        yield test_client
