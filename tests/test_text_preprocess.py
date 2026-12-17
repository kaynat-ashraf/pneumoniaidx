from pneumoniadx.data.text_preprocess import (asserted_concepts, deidentify, extract_entities,
                                              negated_concepts, normalize, parse_sections,
                                              region_from_text)


def test_deidentify_removes_identifiers():
    t = "Dr. Ahmed saw patient on 12/03/2024, MRN: AB123456, call 0300-1234567 or a@b.com. XXXX"
    out = deidentify(t)
    for bad in ("Ahmed", "12/03/2024", "AB123456", "a@b.com", "XXXX"):
        assert bad not in out


def test_deidentify_iu_age_placeholder():
    assert deidentify("XXXX-year-old with cough") == "adult patient with cough"


def test_normalize_expands_abbreviations():
    out = normalize("54 yo pt c/o SOB w/ fever")
    assert "54-year-old" in out and "shortness of breath" in out and "complaints of" in out


def test_parse_sections():
    s = parse_sections("INDICATION: cough\nFINDINGS: Clear lungs.\nIMPRESSION: Normal.")
    assert s["indication"] == "cough" and s["findings"] == "Clear lungs." and s["impression"] == "Normal."


def test_negation_basic():
    t = "No focal consolidation, pleural effusion or pneumothorax."
    assert asserted_concepts(t) == set()
    assert {"consolidation", "pleural_effusion", "pneumothorax"} <= negated_concepts(t)


def test_assertion_and_clause_boundary():
    t = "Denies fever but has productive cough."
    assert "fever" in negated_concepts(t)
    assert "cough" in asserted_concepts(t)


def test_post_negation_and_rule_out():
    assert "pneumonia" in negated_concepts("Pneumonia is unlikely.")
    assert "pneumonia" in negated_concepts("Indication: rule out pneumonia.")
    assert "pneumonia" in asserted_concepts("Cannot rule out pneumonia.")


def test_positive_findings_and_hyphenated():
    t = "Right lower lobe consolidation consistent with pneumonia-related opacity."
    assert {"consolidation", "pneumonia"} <= asserted_concepts(t, "finding")


def test_symptom_mapping():
    ents = {e.concept for e in extract_entities("SOB and chills, coughing up blood")}
    assert {"dyspnea", "chills", "hemoptysis"} <= ents


def test_region_from_text():
    assert region_from_text("opacity in the right lower lobe") == {"side": "right", "zone": "lower"}
    assert region_from_text("clear lungs") is None
