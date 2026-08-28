import pytest

from agent_eval.engine.extraction import FactExtractor

extractor = FactExtractor()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm looking for something around a crore.", {"budget": 10_000_000}),
        (
            "I'm looking for a 3BHK around 1.2 crore.",
            {"configuration": "3BHK", "budget": 12_000_000},
        ),
        (
            "मुझे 3BHK चाहिए, बजट करीब एक करोड़ है।",
            {"configuration": "3BHK", "budget": 10_000_000},
        ),
        (
            "Mujhe 3BHK chahiye, budget ek crore ke aas paas hai.",
            {"configuration": "3BHK", "budget": 10_000_000},
        ),
        ("My budget is ₹1 crore.", {"budget": 10_000_000}),
        ("I can stretch to ₹1.2 crore.", {"budget": 12_000_000}),
        ("Within three months.", {"timeline_months": 3}),
        ("3 months", {"timeline_months": 3}),
        ("तीन महीने में", {"timeline_months": 3}),
        ("teen mahine mein", {"timeline_months": 3}),
        ("Looking for something around 80 lakh.", {"budget": 8_000_000}),
        ("No relevant info here.", {}),
    ],
)
def test_extract_turn(text: str, expected: dict):
    facts = extractor.extract_turn(text)
    for key, value in expected.items():
        assert facts.get(key) == value, f"text={text!r} facts={facts!r}"
    assert set(facts.keys()) == set(expected.keys()), f"text={text!r} facts={facts!r}"
