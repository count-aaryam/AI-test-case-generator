import json
import logging
import os
import re
from enum import Enum
from typing import Any

import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.0-flash"
MIN_TEST_CASES = 8

SYSTEM_PROMPT = """You are a senior QA engineer with deep experience in manual and automated testing.

Your job is to produce high-quality, executable test cases from software requirements.

Quality rules:
- Every test case must be independently runnable and verifiable.
- Steps must be atomic, ordered, and written as clear user or tester actions.
- Expected results must be observable outcomes, not vague statements.
- Cover happy paths (Functional), invalid inputs and failure paths (Negative), and boundary/limit conditions (Edge).
- Prioritize High for core user flows and security-sensitive behavior; Medium for standard validation; Low for cosmetic or rare scenarios.
- Use concise, professional QA language. Do not invent features not implied by the requirements.
- Return JSON only. No markdown, prose, or code fences."""

USER_PROMPT = """Analyze the requirement below and generate a comprehensive test suite.

Requirement:
{requirement}

Return a JSON array with this exact schema (no wrapper object):
[
  {{
    "id": "TC-001",
    "title": "Short descriptive title",
    "type": "Functional",
    "steps": ["Step 1", "Step 2"],
    "expected": "Clear observable expected outcome",
    "priority": "High"
  }}
]

Field constraints:
- id: sequential format TC-001, TC-002, ...
- type: exactly one of "Functional", "Negative", "Edge"
- steps: non-empty array of strings; each step is one action
- expected: single string describing the pass criteria
- priority: exactly one of "High", "Medium", "Low"

Coverage requirements:
- At least {min_cases} test cases total
- Include Functional, Negative, and Edge cases where applicable
- Each major requirement clause should map to at least one test case"""


class LLMError(Exception):
    """Raised when the LLM client encounters an unrecoverable error."""


class TestCaseType(str, Enum):
    FUNCTIONAL = "Functional"
    NEGATIVE = "Negative"
    EDGE = "Edge"


class TestCasePriority(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class GeneratedTestCase(BaseModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    type: TestCaseType
    steps: list[str] = Field(min_length=1)
    expected: str = Field(min_length=1)
    priority: TestCasePriority


_test_case_list_adapter = TypeAdapter(list[GeneratedTestCase])


def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMError("GEMINI_API_KEY environment variable is not set.")
    return api_key


def _configure_genai(api_key: str | None = None) -> None:
    key = (api_key or _get_api_key()).strip()
    if not key:
        raise LLMError("Gemini API key is not configured.")
    genai.configure(api_key=key)


def _parse_json_array(raw: str) -> Any:
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Failed to parse JSON from LLM response: {exc}") from exc

    if isinstance(payload, dict):
        for key in ("test_cases", "tests", "cases", "data"):
            if key in payload and isinstance(payload[key], list):
                return payload[key]
        raise LLMError("LLM response was an object, expected a JSON array of test cases.")

    if not isinstance(payload, list):
        raise LLMError("LLM response must be a JSON array of test cases.")

    return payload


def _validate_test_cases(payload: Any) -> list[dict[str, Any]]:
    try:
        validated = _test_case_list_adapter.validate_python(payload)
    except ValidationError as exc:
        raise LLMError(f"LLM response does not match required test case schema: {exc}") from exc

    if len(validated) < 1:
        raise LLMError("LLM returned an empty test case list.")

    return [item.model_dump(mode="json") for item in validated]


def generate_test_cases(
    requirement: str,
    *,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Generate structured test cases from a requirement string using Gemini.

    Returns a list of dicts with keys: id, title, type, steps, expected, priority.
    """
    if not requirement or not requirement.strip():
        raise ValueError("Requirement text cannot be empty.")

    _configure_genai(api_key)

    model = genai.GenerativeModel(
        model_name=DEFAULT_MODEL,
        system_instruction=SYSTEM_PROMPT,
    )

    prompt = USER_PROMPT.format(
        requirement=requirement.strip(),
        min_cases=MIN_TEST_CASES,
    )

    config = GenerationConfig(
        temperature=0.25,
        response_mime_type="application/json",
    )

    try:
        response = model.generate_content(prompt, generation_config=config)
        text = response.text
        if not text:
            raise LLMError("Gemini returned an empty response.")

        payload = _parse_json_array(text.strip())
        return _validate_test_cases(payload)
    except LLMError:
        raise
    except Exception as exc:
        logger.exception("Test case generation failed")
        raise LLMError(f"Gemini API call failed: {exc}") from exc


class LLMClient:
    """Thin wrapper around the Google Gemini API for shared service use."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.3,
    ) -> None:
        self._api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self._model_name = model
        self._temperature = temperature
        self._model: genai.GenerativeModel | None = None

        if self._api_key:
            self._configure()

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _configure(self) -> None:
        if not self._api_key:
            raise LLMError("Gemini API key is not configured.")
        genai.configure(api_key=self._api_key)
        self._model = genai.GenerativeModel(self._model_name)

    def update_api_key(self, api_key: str) -> None:
        self._api_key = api_key.strip()
        self._configure()

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        if not self._model:
            raise LLMError("Gemini API key is not configured.")

        model = (
            genai.GenerativeModel(
                self._model_name,
                system_instruction=system_instruction,
            )
            if system_instruction
            else self._model
        )

        config = GenerationConfig(
            temperature=temperature if temperature is not None else self._temperature,
        )

        try:
            response = model.generate_content(prompt, generation_config=config)
            text = response.text
            if not text:
                raise LLMError("Gemini returned an empty response.")
            return text.strip()
        except LLMError:
            raise
        except Exception as exc:
            logger.exception("Gemini API call failed")
            raise LLMError(f"Gemini API call failed: {exc}") from exc

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> Any:
        raw = self.generate(
            prompt,
            system_instruction=system_instruction,
            temperature=temperature,
        )
        cleaned = raw.strip()
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Failed to parse JSON from LLM response: {exc}") from exc
