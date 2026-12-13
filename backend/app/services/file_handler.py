import csv
import math
import uuid

from pathlib import Path
from io import StringIO


MAX_FILE_SIZE = 10 * 1024 * 1024

STORAGE_DIR = Path(__file__).resolve().parents[2] / "storage" / "uploads"


def validate_csv(contents: bytes):
    """
    Validate vibration CSV structure and signal values.
    Required columns: time, vibration.
    """

    if not contents:
        raise ValueError("Uploaded file is empty")

    if len(contents) > MAX_FILE_SIZE:
        raise ValueError("File exceeds the 10 MB size limit")

    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("CSV must use UTF-8 encoding")

    try:
        reader = csv.reader(StringIO(text))
        rows = list(reader)
    except csv.Error:
        raise ValueError("Invalid CSV structure")

    if not rows:
        raise ValueError("CSV contains no data")

    rows = [row for row in rows if any(cell.strip() for cell in row)]

    if len(rows) < 3:
        raise ValueError(
            "CSV must contain a header and at least two data rows"
        )

    headers = [cell.strip().lower() for cell in rows[0]]

    if len(set(headers)) != len(headers):
        raise ValueError("CSV contains duplicate column names")

    if "time" not in headers or "vibration" not in headers:
        raise ValueError(
            "CSV must contain 'time' and 'vibration' columns"
        )

    column_count = len(headers)

    if any(len(row) != column_count for row in rows):
        raise ValueError("CSV contains inconsistent column counts")

    data_rows = rows[1:]

    time_index = headers.index("time")
    vibration_index = headers.index("vibration")

    previous_time = None

    for row_number, row in enumerate(data_rows, start=2):

        if any(not cell.strip() for cell in row):
            raise ValueError("CSV contains missing values")

        numbers = []

        for column_number, value in enumerate(row, start=1):
            try:
                number = float(value)
            except ValueError:
                raise ValueError(
                    f"Non-numeric value at row {row_number}, "
                    f"column {column_number}"
                )

            if not math.isfinite(number):
                raise ValueError(
                    f"Invalid numeric value at row {row_number}, "
                    f"column {column_number}"
                )

            numbers.append(number)

        timestamp = numbers[time_index]

        if timestamp < 0:
            raise ValueError(
                f"Negative timestamp at row {row_number}"
            )

        if previous_time is not None and timestamp <= previous_time:
            raise ValueError(
                f"Timestamps must be strictly increasing. "
                f"Error at row {row_number}"
            )

        previous_time = timestamp

    return {
        "columns": headers,
        "row_count": len(data_rows),
        "column_count": column_count
    }


def save_file(contents: bytes):
    """
    Save a validated CSV with a unique generated filename.
    """

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    file_id = uuid.uuid4().hex
    filename = f"{file_id}.csv"

    file_path = STORAGE_DIR / filename

    file_path.write_bytes(contents)

    return {
        "stored_filename": filename,
        "file_path": str(file_path)
    }
