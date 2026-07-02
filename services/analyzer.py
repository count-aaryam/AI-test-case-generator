import logging

from models import RequirementAnalysis
from services.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)

ANALYSIS_SYSTEM_PROMPT = (
    "You are a senior QA analyst. Analyze software requirements and return "
    "structured JSON only. Be thorough but concise."
)

ANALYSIS_USER_PROMPT = """Analyze the following software requirements and return JSON with this exact structure:

{{
  "summary": "One-paragraph summary",
  "features": ["feature 1", "feature 2"],
  "user_stories": ["As a ..., I want ..., so that ..."],
  "acceptance_criteria": ["Given ..., When ..., Then ..."],
  "assumptions": ["assumption 1"],
  "risks": ["risk 1"]
}}

Requirements:
{requirements}
"""


class RequirementAnalyzer:
    """Extracts structured insights from raw requirement text."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def analyze(self, requirements: str) -> RequirementAnalysis:
        if not requirements.strip():
            raise ValueError("Requirements text cannot be empty.")

        prompt = ANALYSIS_USER_PROMPT.format(requirements=requirements.strip())

        try:
            payload = self._llm.generate_json(
                prompt,
                system_instruction=ANALYSIS_SYSTEM_PROMPT,
                temperature=0.2,
            )
            return RequirementAnalysis.model_validate(payload)
        except LLMError:
            raise
        except Exception as exc:
            logger.exception("Requirement analysis failed")
            raise LLMError(f"Requirement analysis failed: {exc}") from exc


def build_analysis_warnings(
    requirements: str,
    analysis: RequirementAnalysis,
) -> list[str]:
    """Derive actionable warnings from requirement text and analysis results."""
    warnings: list[str] = []

    if len(requirements.strip()) < 80:
        warnings.append("Requirements text is brief; test coverage may be incomplete.")

    if not analysis.features:
        warnings.append("No distinct features were identified in the requirements.")

    if not analysis.user_stories:
        warnings.append("No user stories could be extracted from the requirements.")

    if not analysis.acceptance_criteria:
        warnings.append("No acceptance criteria were found; expected results may be inferred.")

    for assumption in analysis.assumptions:
        warnings.append(f"Assumption: {assumption}")

    for risk in analysis.risks:
        warnings.append(f"Risk: {risk}")

    return warnings
