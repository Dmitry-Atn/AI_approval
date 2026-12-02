import json
from pathlib import Path

import pytest
from conftest import ATTACHMENT_TEXT, FORM_TEXT, FakeClient, assessment_data

from ai_approval.assessment import assess_packet
from ai_approval.cli import main
from ai_approval.decision import decide
from ai_approval.evidence import resolve_mrn, validate_mrn_evidence
from ai_approval.models import MRNEvidence, OperationalError, Page, Reference
from ai_approval.reader import read_packet


@pytest.mark.parametrize("label", ["MRN", "Medical Record Number"])
def test_form_mrn_is_a_string_and_preserves_leading_zeros(pdf_factory, label):
    text = FORM_TEXT.replace("MRN: 000742", f"{label}: 000742")
    packet = read_packet([pdf_factory("form.pdf", [text])])
    assert packet.form.patient.mrn == "000742"
    assert packet.form.field_references["patient.mrn"][0].page == 1
    assert not packet.essential_issues


def test_form_mrn_can_continue_across_pages(pdf_factory):
    point = FORM_TEXT.index("MRN:") + len("MRN:")
    packet = read_packet([pdf_factory("form.pdf", [FORM_TEXT[:point], FORM_TEXT[point:]])])
    assert packet.form.patient.mrn == "000742"
    assert [ref.page for ref in packet.form.field_references["patient.mrn"]] == [1, 2]


def test_mrn_comes_from_confirmed_attachment_when_form_has_none(pdf_factory, capsys):
    paths = [
        pdf_factory("form.pdf", [FORM_TEXT.replace("MRN: 000742\n", "")]),
        pdf_factory("note.pdf", [ATTACHMENT_TEXT]),
    ]
    packet = read_packet(paths)
    assert packet.form.patient.mrn is None
    client = FakeClient(assessment_data(packet))
    client.data["patient_mrns"][0]["references"].append(
        {"source_id": packet.form_source_id, "page": 1}
    )
    assert main(list(map(str, paths)), client=client) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["patient"]["mrn"] == "000742"
    assert report["recommendation"]["status"] == "APPROVE"
    assert "000742" not in err
    assert len(client.calls) == 1


def test_undocumented_mrn_is_not_inferred_from_case_or_medicare_id(pdf_factory):
    text = FORM_TEXT.replace("MRN: 000742", "Medicare ID (MBI): 000742")
    paths = [
        pdf_factory("form.pdf", [text]),
        pdf_factory("note.pdf", [ATTACHMENT_TEXT.replace("MRN: 000742\n", "")]),
    ]
    packet = read_packet(paths)
    data = assessment_data(packet)
    data["patient_mrns"] = []
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.patient.mrn is None


def test_medicare_identifier_is_not_accepted_as_mrn_evidence(pdf_factory):
    paths = [
        pdf_factory("form.pdf", [FORM_TEXT.replace("MRN: 000742", "Medicare ID (MBI): 000742")]),
        pdf_factory("note.pdf", [ATTACHMENT_TEXT.replace("MRN: 000742\n", "")]),
    ]
    packet = read_packet(paths)
    data = assessment_data(packet)
    data["patient_mrns"][0]["references"] = [{"source_id": packet.form_source_id, "page": 1}]
    with pytest.raises(OperationalError, match="mrn_not_supported"):
        assess_packet(packet, client=FakeClient(data))


def test_numeric_mrn_response_is_rejected_instead_of_losing_leading_zeros(packet):
    data = assessment_data(packet)
    data["patient_mrns"][0]["value"] = 742
    with pytest.raises(OperationalError, match="schema_validation"):
        assess_packet(packet, client=FakeClient(data))


def test_conflicting_mrns_require_review_without_silently_picking(packet):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[0].text = (
        packet.attachments[0].pages[0].text.replace("MRN: 000742", "MRN: OTHER-008")
    )
    data = assessment_data(packet)
    data["patient_mrns"][0]["value"] = "OTHER-008"
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.patient.mrn is None
    assert report.recommendation.status == "MANUAL_REVIEW"
    assert "Conflicting documented MRNs" in report.recommendation.reason
    assert "OTHER-008" not in report.recommendation.reason


@pytest.mark.parametrize("second_label", ["MRN", "Medical Record Number"])
def test_conflicting_labels_in_form_are_local_validation_issues(pdf_factory, second_label):
    text = FORM_TEXT.replace("MRN: 000742", f"MRN: 000742\n{second_label}: OTHER-008")
    paths = [pdf_factory("form.pdf", [text]), pdf_factory("note.pdf", [ATTACHMENT_TEXT])]
    packet = read_packet(paths)
    assert packet.form.patient.mrn is None
    assert any(issue.field == "patient.mrn" for issue in packet.essential_issues)
    report = decide(packet, assess_packet(packet, client=FakeClient(assessment_data(packet))))
    assert report.patient.mrn is None
    assert report.recommendation.status == "MANUAL_REVIEW"


def test_identity_no_cannot_return_attachment_mrn(packet):
    data = assessment_data(packet)
    data["patient_matches"][0].update(verdict="NO", issue="conflicting_identity")
    data["clinical"] = None
    with pytest.raises(OperationalError, match="unconfirmed_patient_mrn"):
        assess_packet(packet, client=FakeClient(data))


def test_mismatched_attachment_identifier_never_reaches_report(pdf_factory):
    paths = [
        pdf_factory("form.pdf", [FORM_TEXT.replace("MRN: 000742\n", "")]),
        pdf_factory("note.pdf", [ATTACHMENT_TEXT.replace("000742", "PRIVATE-OTHER-ID")]),
    ]
    packet = read_packet(paths)
    data = assessment_data(packet)
    data["patient_matches"][0].update(
        verdict="NO", issue="conflicting_identity", reason="PRIVATE-OTHER-ID"
    )
    data["clinical"] = None
    data["patient_mrns"] = []
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.patient.mrn is None
    assert "PRIVATE-OTHER-ID" not in report.model_dump_json()


@pytest.mark.parametrize("mutation", ["invented", "unknown_source", "wrong_page", "no_refs"])
def test_invalid_mrn_evidence_is_rejected(packet, mutation):
    data = assessment_data(packet)
    evidence = data["patient_mrns"][0]
    if mutation == "invented":
        evidence["value"] = "NOT-DOCUMENTED"
    elif mutation == "unknown_source":
        evidence["references"][0]["source_id"] = "unknown"
    elif mutation == "wrong_page":
        evidence["references"][0]["page"] = 999
    else:
        evidence["references"] = []
    with pytest.raises(OperationalError) as error:
        assess_packet(packet, client=FakeClient(data))
    assert error.value.category == "invalid_response"
    assert "NOT-DOCUMENTED" not in str(error.value)


def test_mrn_evidence_can_span_adjacent_pages(packet):
    packet = packet.model_copy(deep=True)
    source = packet.attachments[0]
    source.pages[0].text += "\nMedical Record Number:"
    source.pages.append(Page(number=2, text="ABC-001"))
    evidence = MRNEvidence(
        value="ABC-001",
        references=[
            Reference(source_id=source.source_id, page=1),
            Reference(source_id=source.source_id, page=2),
        ],
    )
    validate_mrn_evidence(packet, [evidence])


def test_identifier_case_is_not_silently_changed(packet):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[0].text += "\nMRN: abc-001"
    evidence = MRNEvidence(
        value="ABC-001", references=[Reference(source_id=packet.attachments[0].source_id, page=1)]
    )
    with pytest.raises(OperationalError, match="mrn_not_supported"):
        validate_mrn_evidence(packet, [evidence])


def test_mrn_label_and_value_cannot_be_joined_across_documents(packet):
    packet.form.patient.mrn = None
    packet.sources[0].pages[0].text += "\nMedical Record Number:"
    packet.attachments[0].pages[0].text = "ABC-001\n" + packet.attachments[0].pages[0].text
    evidence = MRNEvidence(
        value="ABC-001",
        references=[Reference(source_id=source.source_id, page=1) for source in packet.sources],
    )
    with pytest.raises(OperationalError, match="mrn_not_supported"):
        validate_mrn_evidence(packet, [evidence])


def test_provided_records_explicitly_support_assignment_mrn():
    packet = read_packet(sorted(Path(__file__).resolve().parents[1].glob("*.pdf")))
    assert packet.form.patient.mrn is None
    evidence = [
        MRNEvidence(value="847291", references=[Reference(source_id=source.source_id, page=1)])
        for source in packet.attachments
    ]
    validate_mrn_evidence(packet, evidence)
    assert resolve_mrn(packet, evidence) == ("847291", None)
