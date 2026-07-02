import logging
from dataclasses import dataclass, field

from pydantic import ValidationError

from models import RequirementAnalysis, TestCase, TestPriority, TestType
from services.llm import LLMError, generate_test_cases

logger = logging.getLogger(__name__)

_TYPE_MAP: dict[str, TestType] = {
    "functional": TestType.FUNCTIONAL,
    "negative": TestType.NEGATIVE,
    "edge": TestType.BOUNDARY,
    "boundary": TestType.BOUNDARY,
}

_PRIORITY_MAP: dict[str, TestPriority] = {
    "high": TestPriority.HIGH,
    "medium": TestPriority.MEDIUM,
    "low": TestPriority.LOW,
}


class TestGenerationError(Exception):
    """Raised when test case generation fails in a user-recoverable way."""


@dataclass(frozen=True)
class GenerationResult:
    """Structured output from a test generation run."""

    test_cases: list[TestCase] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)
    source_count: int = 0


class TestCaseGenerator:
    """Orchestrates Gemini test case generation with validation and safe parsing."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key.strip() if api_key else None

    def generate(
        self,
        requirement: str,
        analysis: RequirementAnalysis | None = None,
        count: int = 10,  # noqa: ARG002 — reserved for future prompt tuning
    ) -> list[TestCase]:
        """Generate validated test cases for Streamlit and downstream export."""
        return self.generate_with_result(requirement, analysis).test_cases

    def generate_with_result(
        self,
        requirement: str,
        analysis: RequirementAnalysis | None = None,
    ) -> GenerationResult:
        normalized = requirement.strip()
        if not normalized:
            raise TestGenerationError("Requirement text cannot be empty.")

        enriched = self._enrich_requirement(normalized, analysis)

        try:
            raw_cases = generate_test_cases(enriched, api_key=self._api_key)
        except ValueError as exc:
            raise TestGenerationError(str(exc)) from exc
        except LLMError as exc:
            raise TestGenerationError(self._humanize_llm_error(exc)) from exc

        if not raw_cases:
            raise TestGenerationError(
                "Gemini returned no test cases. Try refining your requirements and retry."
            )

        test_cases, warnings = self._parse_test_cases(raw_cases)

        if not test_cases:
            raise TestGenerationError(
                "All test cases from the model response failed validation. "
                "Please retry with clearer requirements."
            )

        logger.info(
            "Generated %d test case(s) from %d raw item(s)",
            len(test_cases),
            len(raw_cases),
        )

        return GenerationResult(
            test_cases=test_cases,
            parse_warnings=warnings,
            source_count=len(raw_cases),
        )

    @staticmethod
    def _enrich_requirement(requirement: str, analysis: RequirementAnalysis | None) -> str:
        if analysis is None:
            return requirement

        sections = [
            requirement,
            "",
            "--- Requirement Analysis Context ---",
            f"Summary: {analysis.summary}",
        ]

        if analysis.features:
            sections.append("Features:")
            sections.extend(f"- {feature}" for feature in analysis.features)

        if analysis.acceptance_criteria:
            sections.append("Acceptance Criteria:")
            sections.extend(f"- {criterion}" for criterion in analysis.acceptance_criteria)

        if analysis.risks:
            sections.append("Known Risks:")
            sections.extend(f"- {risk}" for risk in analysis.risks)

        return "\n".join(sections)

    @staticmethod
    def _humanize_llm_error(exc: LLMError) -> str:
        message = str(exc)
        lowered = message.lower()

        if "empty response" in lowered:
            return "Gemini returned an empty response. Please try again."
        if "failed to parse json" in lowered or "json" in lowered:
            return (
                "Gemini returned invalid JSON. "
                "This is usually transient — please retry generation."
            )
        if "schema" in lowered or "validation" in lowered:
            return (
                "Gemini returned test cases in an unexpected format. "
                "Please retry with more detailed requirements."
            )
        if "gemini_api_key" in lowered or "api key" in lowered:
            return "Gemini API key is missing or invalid. Check your configuration."

        return f"Test generation failed: {message}"

    def _parse_test_cases(self, raw_cases: list[dict]) -> tuple[list[TestCase], list[str]]:
        parsed: list[TestCase] = []
        warnings: list[str] = []

        for index, item in enumerate(raw_cases):
            if not isinstance(item, dict):
                warnings.append(f"Item {index + 1}: expected an object, got {type(item).__name__}.")
                continue

            try:
                parsed.append(self._map_to_test_case(item, index))
            except (ValidationError, ValueError, KeyError) as exc:
                case_id = item.get("id", f"item-{index + 1}")
                warnings.append(f"{case_id}: skipped due to validation error — {exc}")
                logger.warning("Skipped invalid test case %s: %s", case_id, exc)

        return parsed, warnings

    @staticmethod
    def _map_to_test_case(data: dict, index: int) -> TestCase:
        title = _require_non_empty_string(data.get("title"), field_name="title")
        steps = _normalize_steps(data.get("steps"))
        expected = _require_non_empty_string(
            data.get("expected") or data.get("expected_result"),
            field_name="expected",
        )

        test_case = TestCase(
            id=_normalize_id(data.get("id"), index),
            title=title,
            description=data.get("description") or title,
            preconditions=str(data.get("preconditions") or ""),
            steps=steps,
            expected_result=expected,
            test_type=_normalize_type(data.get("type") or data.get("test_type")),
            priority=_normalize_priority(data.get("priority")),
            requirement_ref=str(data.get("requirement_ref") or ""),
        )
        return test_case


def _require_non_empty_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _normalize_id(value: object, index: int) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return f"TC-{index + 1:03d}"


def _normalize_steps(value: object) -> list[str]:
    if isinstance(value, list):
        steps = [step.strip() for step in value if isinstance(step, str) and step.strip()]
        if steps:
            return steps
        raise ValueError("steps must contain at least one non-empty string")

    if isinstance(value, str) and value.strip():
        steps = [line.strip() for line in value.split("\n") if line.strip()]
        if steps:
            return steps

    raise ValueError("steps must be a non-empty list of strings")


def _normalize_type(value: object) -> TestType:
    if not isinstance(value, str):
        return TestType.FUNCTIONAL
    return _TYPE_MAP.get(value.strip().lower(), TestType.FUNCTIONAL)


def _normalize_priority(value: object) -> TestPriority:
    if not isinstance(value, str):
        return TestPriority.MEDIUM
    return _PRIORITY_MAP.get(value.strip().lower(), TestPriority.MEDIUM)
