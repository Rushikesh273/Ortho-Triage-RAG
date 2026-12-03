"""Tests for the urgency rules in utils/slm_rag.py. Rules may raise urgency, never lower it."""
from utils.slm_rag import _decide, _max_level, _nlp_minimum, _shares_content, case_severity


def test_safety_floor_overrides_low_model_answer():
    level, source = _decide("Low", floor=True)
    assert level == "High"
    assert source == "safety_floor_overrode_slm"


def test_model_answer_kept_when_no_rule_applies():
    assert _decide("Medium", floor=False) == ("Medium", "slm")


def test_nlp_minimum_raises_low_model_answer():
    assert _decide("Low", floor=False, minimum="Medium") == ("Medium", "nlp_minimum_raised_slm")


def test_unverified_answer_is_at_least_medium():
    level, source = _decide("Low", floor=False, verified=False)
    assert level == "Medium"
    assert source == "slm_unverified"


def test_no_model_answer_defaults_to_high():
    assert _decide(None, floor=False)[0] == "High"


def test_rules_never_lower_urgency():
    assert _max_level("High", "Low") == "High"
    assert _max_level("Low", "Medium") == "Medium"


def test_nlp_minimum_fall_or_pain_is_medium():
    assert _nlp_minimum({"pain_score": 2, "mechanism": "fall", "symptoms": []}) == "Medium"
    assert _nlp_minimum({"pain_score": 6, "mechanism": "", "symptoms": []}) == "Medium"


def test_nlp_minimum_minor_injury_is_low():
    assert _nlp_minimum({"pain_score": 3, "mechanism": "sports injury", "symptoms": ["swelling"]}) == "Low"


def test_mild_pain_without_red_flags_is_mild_severity():
    assert case_severity({"pain_score": 3, "symptoms": []}) == "mild"


def test_red_flag_makes_case_severe():
    assert case_severity({"pain_score": 2, "red_flags": ["deformity"]}) == "severe"


def test_citation_check_rejects_unrelated_claim():
    evidence = "Check the circulation, sensation and movement of the limb after any fracture."
    assert _shares_content("circulation and sensation should be checked", evidence)
    assert not _shares_content("aspirin dosage for children", evidence)
