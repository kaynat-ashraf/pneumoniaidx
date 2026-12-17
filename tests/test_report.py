from pneumoniadx.evaluation.text_metrics import bleu1, rouge_l_f1
from pneumoniadx.models.llm import build_prompt
from pneumoniadx.report.generator import parse_generated, template_report
from pneumoniadx.report.verifier import verify_report


def test_text_metrics():
    assert rouge_l_f1("no pneumonia seen", "no pneumonia seen") == 1.0
    assert rouge_l_f1("a b c", "x y z") == 0.0
    assert 0 < bleu1("clear lungs bilaterally", "clear lungs") <= 1


def test_prompt_contains_evidence():
    p = build_prompt("cough", 0.87, "right lower zone")
    assert "0.87" in p and "right lower zone" in p and "cough" in p and p.endswith("### Report:\n")
    assert "No clinical history provided." in build_prompt("", 0.1, None)


def test_template_positive_and_negative_pass_verification():
    sym = "54-year-old male. fever and productive cough for 4 days"
    pos = template_report(0.91, 0.5, "right lower zone", sym)
    v = verify_report(pos.text, 0.91, 0.5, {"side": "right", "zone": "lower"}, sym)
    assert v.status == "consistent", v.to_dict()
    neg = template_report(0.05, 0.5, None, sym)
    v = verify_report(neg.text, 0.05, 0.5, {"side": "left", "zone": "mid"}, sym)
    assert v.status == "consistent", v.to_dict()


def test_verifier_flags_contradiction():
    v = verify_report("FINDINGS: Right lower lobe pneumonia. IMPRESSION: Pneumonia.", 0.1, 0.5)
    assert v.status == "inconsistent"
    v = verify_report("FINDINGS: No focal consolidation. IMPRESSION: Normal.", 0.95, 0.5)
    assert v.status == "inconsistent"


def test_verifier_flags_unsupported_and_ungrounded():
    txt = "FINDINGS: Right lower lobe consolidation with a small pleural effusion and fever. IMPRESSION: Pneumonia."
    v = verify_report(txt, 0.9, 0.5, {"side": "right", "zone": "lower"}, "cough for 3 days")
    assert v.status == "needs_review"
    assert "pleural_effusion" in v.unsupported_findings and "symptom: fever" in v.unsupported_findings


def test_verifier_localisation_and_borderline():
    txt = "FINDINGS: Left lower lobe consolidation. IMPRESSION: Pneumonia."
    v = verify_report(txt, 0.9, 0.5, {"side": "right", "zone": "lower"}, "")
    assert any(c.name == "localisation_vs_gradcam" and not c.passed for c in v.checks)
    v = verify_report("FINDINGS: Consolidation. IMPRESSION: Pneumonia.", 0.53, 0.5)
    assert any(c.name == "confidence_band" and not c.passed for c in v.checks)


def test_degenerate_llm_output_detected():
    from pneumoniadx.report.generator import ReportDraft, ReportGenerator, is_degenerate
    assert is_degenerate(ReportDraft(". " * 80, "", "llm"))
    assert is_degenerate(ReportDraft("the the the the the the the the the the", "", "llm"))
    assert not is_degenerate(ReportDraft("Lungs are clear. No focal consolidation.", "No acute disease.", "llm"))

    class Junk:      # stand-in for a model that loops; generator must fall back to the template
        pass
    g = ReportGenerator(model=Junk(), tokenizer=Junk())
    import pneumoniadx.models.llm as llm
    orig, llm.generate_text = llm.generate_text, lambda *a, **k: ". . . . . . . . . . . . . . . . . . . . ."
    try:
        assert g.generate(0.9, 0.5, "right lower zone", "cough").source == "template"
    finally:
        llm.generate_text = orig


def test_parse_generated():
    d = parse_generated("FINDINGS: Clear lungs. IMPRESSION: Normal chest.")
    assert d.findings == "Clear lungs." and d.impression == "Normal chest."
    assert parse_generated("just text").findings == "just text"
