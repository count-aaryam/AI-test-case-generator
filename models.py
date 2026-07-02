from enum import Enum

from pydantic import BaseModel, Field


class TestPriority(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class TestType(str, Enum):
    FUNCTIONAL = "Functional"
    NEGATIVE = "Negative"
    BOUNDARY = "Boundary"
    INTEGRATION = "Integration"
    UI = "UI"
    SECURITY = "Security"


class RequirementAnalysis(BaseModel):
    summary: str = Field(description="Brief summary of the requirements")
    features: list[str] = Field(default_factory=list)
    user_stories: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


class TestCase(BaseModel):
    id: str
    title: str
    description: str
    preconditions: str = ""
    steps: list[str] = Field(default_factory=list)
    expected_result: str
    test_type: TestType = TestType.FUNCTIONAL
    priority: TestPriority = TestPriority.MEDIUM
    requirement_ref: str = ""
