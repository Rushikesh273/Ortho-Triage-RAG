"""Tests for the rule-based NLP in utils/nlp.py. No model or network needed."""
from utils.nlp import (extract_entities, extract_symptoms, negated_findings,
                       safety_findings, suggest_red_flags)


def test_negated_numbness_is_not_a_safety_finding():
    assert safety_findings("patient says no numbness in the foot") == []


def test_stated_numbness_is_a_safety_finding():
    assert safety_findings("his toes are numb") != []


def test_negated_symptom_is_dropped_and_recorded_as_negated():
    note = "no swelling, but pain is bad"
    assert "swelling" not in extract_symptoms(note)
    assert "swelling" in negated_findings(note)


def test_negation_stops_at_clause_break():
    # "no" applies to swelling only, not to the bruising in the next clause
    note = "no swelling. bruising on the shin"
    assert "bruising" in extract_symptoms(note)


def test_entities_from_plain_description():
    ex = extract_entities("40 year old man fell from a ladder, right lower leg deformed, pain 9/10")
    assert ex["age"] == 40
    assert ex["sex"] == "Male"
    assert ex["pain_score"] == 9
    assert ex["side"] == "right"
    assert ex["injury_site"] == "Lower leg"
    assert ex["mechanism"] == "fall"
    assert "deformity" in ex["symptoms"]


def test_pain_out_of_range_is_ignored():
    assert extract_entities("pain 45/10")["pain_score"] is None


def test_red_flags_suggested_for_form_prefill():
    flags = suggest_red_flags("foot is cold and grey, weak pulse")
    assert "cold, pale, blue or grey limb" in flags
    assert "weak or absent pulse" in flags


def test_no_red_flags_for_minor_sprain():
    assert suggest_red_flags("twisted left ankle playing football, mild swelling, pain 3/10") == []
