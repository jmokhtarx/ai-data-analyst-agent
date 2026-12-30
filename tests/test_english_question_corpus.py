"""Coverage and reproducibility checks for the English NL benchmark corpus."""

from collections import Counter

import pytest

from tools.english_question_corpus import CASES
from tools.planner import analytical_action


def test_english_question_corpus_has_over_300_distinct_cases_and_styles():
    assert len(CASES) >= 300
    assert len({case.id for case in CASES}) == len(CASES)
    assert len({case.question for case in CASES}) == len(CASES)
    assert {case.style for case in CASES} >= {
        "formal", "polite_question", "business", "conversational", "short_command",
        "technical", "informal", "contextual", "indirect", "typo",
    }


def test_english_question_corpus_covers_distinct_capability_families():
    counts = Counter(case.family for case in CASES)
    assert len(counts) >= 40
    assert set(counts.values()) == {10}
    assert {case.expected_route for case in CASES} >= {
        "dataset_overview", "query_dataset", "advanced_analysis", "create_chart",
        "clarify", "unsupported_analysis", "report_export_ui",
    }
    assert any(case.context for case in CASES)
    assert any(case.style == "typo" for case in CASES)


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if case.family in {
        "relationship", "price_anomaly", "revenue_contribution",
        "unsupported_forecast", "unsupported_causality",
    }],
    ids=lambda case: case.id,
)
def test_deterministic_intent_routes_cover_supported_english_variations(case):
    decision = analytical_action(case.question)
    assert decision is not None, case.question
    assert decision["tool"] == case.expected_route, case.question
