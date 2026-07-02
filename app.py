import logging
import os

import streamlit as st
from dotenv import load_dotenv

from models import RequirementAnalysis, TestCase
from services.analyzer import RequirementAnalyzer, build_analysis_warnings
from services.llm import LLMClient, LLMError
from services.test_generator import TestCaseGenerator, TestGenerationError
from utils.exporter import TestCaseExporter

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PAGE_TITLE = "AI Test Case Generator"


def init_session_state() -> None:
    defaults: dict = {
        "analysis": None,
        "warnings": [],
        "test_cases": [],
        "llm_client": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_llm_client(api_key: str) -> LLMClient:
    if st.session_state.llm_client is None:
        st.session_state.llm_client = LLMClient(api_key=api_key)
    elif api_key:
        st.session_state.llm_client.update_api_key(api_key)
    return st.session_state.llm_client


def render_sidebar(test_cases: list[TestCase]) -> str:
    st.sidebar.header("Export")

    if test_cases:
        exporter = TestCaseExporter()
        st.sidebar.download_button(
            label="Download JSON",
            data=exporter.to_json_bytes(test_cases),
            file_name="test_cases.json",
            mime="application/json",
            use_container_width=True,
        )
        st.sidebar.download_button(
            label="Download CSV",
            data=exporter.to_csv_bytes(test_cases),
            file_name="test_cases.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.sidebar.caption("Generate test cases to enable export.")

    st.sidebar.divider()
    st.sidebar.caption("Settings")

    return st.sidebar.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Set GEMINI_API_KEY in .env or enter it here.",
    )


def render_warnings(warnings: list[str]) -> None:
    st.subheader("Requirement Analysis Warnings")

    if not warnings:
        st.success("No issues detected during requirement analysis.")
        return

    for warning in warnings:
        st.warning(warning)


def render_test_cases_json(test_cases: list[TestCase]) -> None:
    st.subheader("Generated Test Cases")
    payload = TestCaseExporter.to_json_string(test_cases)
    st.code(payload, language="json")


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .block-container { padding-top: 2rem; max-width: 960px; }
            div[data-testid="stSidebar"] { background-color: #f8f9fb; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session_state()

    api_key = render_sidebar(st.session_state.test_cases)

    st.title(PAGE_TITLE)
    st.caption("Paste requirements below and generate structured QA test cases.")

    requirements = st.text_area(
        "Requirements",
        height=200,
        placeholder=(
            "Describe the feature, user stories, or acceptance criteria you want test cases for."
        ),
        label_visibility="collapsed",
    )

    generate_clicked = st.button("Generate Test Cases", type="primary")

    if not api_key:
        st.info("Enter your Gemini API key in the sidebar to get started.")
        return

    if not generate_clicked:
        if st.session_state.warnings:
            st.divider()
            render_warnings(st.session_state.warnings)
        if st.session_state.test_cases:
            st.divider()
            render_test_cases_json(st.session_state.test_cases)
        return

    if not requirements.strip():
        st.error("Please enter requirements before generating test cases.")
        return

    llm = get_llm_client(api_key)
    analyzer = RequirementAnalyzer(llm)
    generator = TestCaseGenerator(api_key=api_key)

    with st.spinner("Analyzing requirements and generating test cases..."):
        try:
            analysis: RequirementAnalysis = analyzer.analyze(requirements)
            result = generator.generate_with_result(requirements, analysis)

            st.session_state.analysis = analysis
            st.session_state.warnings = build_analysis_warnings(requirements, analysis)
            st.session_state.warnings.extend(result.parse_warnings)
            st.session_state.test_cases = result.test_cases
        except (LLMError, TestGenerationError, ValueError) as exc:
            st.error(str(exc))
            return

    st.divider()
    render_warnings(st.session_state.warnings)
    st.divider()
    render_test_cases_json(st.session_state.test_cases)


if __name__ == "__main__":
    main()
