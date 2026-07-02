import json
from io import StringIO
from pathlib import Path

import pandas as pd

from models import TestCase


class TestCaseExporter:
    """Exports test cases to CSV and JSON formats."""

    @staticmethod
    def to_dicts(test_cases: list[TestCase]) -> list[dict]:
        return [tc.model_dump(mode="json") for tc in test_cases]

    @classmethod
    def to_json_string(cls, test_cases: list[TestCase], *, indent: int = 2) -> str:
        payload = {"test_cases": cls.to_dicts(test_cases)}
        return json.dumps(payload, indent=indent, ensure_ascii=False)

    @classmethod
    def to_csv_string(cls, test_cases: list[TestCase]) -> str:
        rows = []
        for tc in test_cases:
            rows.append(
                {
                    "id": tc.id,
                    "title": tc.title,
                    "description": tc.description,
                    "preconditions": tc.preconditions,
                    "steps": " | ".join(tc.steps),
                    "expected_result": tc.expected_result,
                    "test_type": tc.test_type.value,
                    "priority": tc.priority.value,
                    "requirement_ref": tc.requirement_ref,
                }
            )
        df = pd.DataFrame(rows)
        buffer = StringIO()
        df.to_csv(buffer, index=False)
        return buffer.getvalue()

    @classmethod
    def to_json_bytes(cls, test_cases: list[TestCase]) -> bytes:
        return cls.to_json_string(test_cases).encode("utf-8")

    @classmethod
    def to_csv_bytes(cls, test_cases: list[TestCase]) -> bytes:
        return cls.to_csv_string(test_cases).encode("utf-8")

    @classmethod
    def save_json(cls, test_cases: list[TestCase], path: str | Path) -> Path:
        target = Path(path)
        target.write_text(cls.to_json_string(test_cases), encoding="utf-8")
        return target

    @classmethod
    def save_csv(cls, test_cases: list[TestCase], path: str | Path) -> Path:
        target = Path(path)
        target.write_bytes(cls.to_csv_bytes(test_cases))
        return target
