from datetime import date
from pathlib import Path

import pytest
from conftest import ATTACHMENT_TEXT, FORM_TEXT

from ai_approval.models import OperationalError
from ai_approval.reader import read_packet


@pytest.mark.parametrize(
    "title",
    [
        "medicare prior authorization request",
        "MEDICARE  PRIOR\nAUTHORIZATION   REQUEST",
        "  Medicare Prior Authorization\nRequest  ",
    ],
)
def test_form_title_not_filename_or_order(pdf_factory, title):
    form = pdf_factory(
        "unfamiliar.pdf", [FORM_TEXT.replace("MEDICARE PRIOR AUTHORIZATION REQUEST", title)]
    )
    note = pdf_factory("01_Prior_Auth_Request_Form.pdf", [ATTACHMENT_TEXT])
    packet = read_packet([note, form])
    assert packet.form_source_id == "source_2"
    assert packet.form.case_id == "SYNTHETIC-123"
    assert packet.form.request.cpt_codes == ["00123", "01234"]
    assert not packet.essential_issues


@pytest.mark.parametrize(
    "body",
    [
        "This note mentions MEDICARE PRIOR AUTHORIZATION REQUEST in its body.",
        "\nMEDICARE PRIOR AUTHORIZATION REQUEST\nwas referenced in this consultation.",
        "\n" * 24 + "MEDICARE PRIOR AUTHORIZATION REQUEST",
    ],
)
def test_title_mention_does_not_make_attachment_a_form(pdf_factory, body):
    path = pdf_factory("request.pdf", [ATTACHMENT_TEXT + body])
    packet = read_packet([path])
    assert packet.form is None
    assert packet.essential_issues[0].code == "form_count"


@pytest.mark.parametrize(
    "split_after",
    [
        "Beneficiary Name:",
        "CPT Code(s):",
        "00123 -",
        "ICD-10 Diagnosis:",
        "Requested DOS:",
        "Investigate the suspicious target using tissue sampling.",
    ],
)
def test_form_fields_continue_across_pages(pdf_factory, split_after):
    point = FORM_TEXT.index(split_after) + len(split_after)
    unsplit = read_packet([pdf_factory("whole.pdf", [FORM_TEXT])])
    split = read_packet([pdf_factory("split.pdf", [FORM_TEXT[:point], FORM_TEXT[point:]])])
    assert split.form.model_dump(exclude={"field_references"}) == unsplit.form.model_dump(
        exclude={"field_references"}
    )
    assert split.essential_issues == unsplit.essential_issues == []
    assert any(len(refs) == 2 for refs in split.form.field_references.values())


def test_full_attachment_order_page_markers_and_duplicate_basenames(pdf_factory):
    form = pdf_factory("form.pdf", [FORM_TEXT])
    a = pdf_factory("a/same.pdf", [ATTACHMENT_TEXT + "Paragraph first half", "second half"])
    b = pdf_factory("b/same.pdf", ["Unfamiliar layout with unrelated columns"])
    packet = read_packet([a, form, b])
    assert [s.filename for s in packet.attachments] == ["same.pdf", "same.pdf"]
    assert len({s.source_id for s in packet.sources}) == 3
    assert [p.number for p in packet.attachments[0].pages] == [1, 2]
    assert "first half" in packet.attachments[0].pages[0].text
    assert "second half" in packet.attachments[0].pages[1].text
    assert "unrelated columns" in packet.attachments[1].pages[0].text


@pytest.mark.parametrize(
    "value,field",
    [
        ("SYNTHETIC-123", "case_id"),
        ("EXAMPLE, AVERY", "patient.name"),
        ("04/03/1960", "patient.date_of_birth"),
        ("Riley Example, MD", "request.requester.name"),
        ("Navigated target biopsy", "request.procedure"),
        (
            "00123 - First procedure description\n01234 - Additional procedure description",
            "request.cpt_codes",
        ),
        ("R91.1 - Pulmonary nodule", "request.diagnoses"),
        ("February 3, 2026", "request.requested_date"),
        ("Example Hospital", "request.facility"),
    ],
)
def test_missing_essential_fields(pdf_factory, value, field):
    packet = read_packet([pdf_factory("form.pdf", [FORM_TEXT.replace(value, "")])])
    assert field in [issue.field for issue in packet.essential_issues]


def test_invalid_date_and_code_description(pdf_factory):
    text = FORM_TEXT.replace("04/03/1960", "02/31/1960").replace(
        "01234 - Additional procedure description", "01234 -"
    )
    packet = read_packet([pdf_factory("form.pdf", [text])])
    assert packet.form.patient.date_of_birth is None
    assert {i.field for i in packet.essential_issues} == {
        "patient.date_of_birth",
        "request.cpt_codes",
    }


def test_image_only_pdf_is_coverage_issue(pdf_factory, paths):
    image_only = pdf_factory("scan.pdf", [""])
    packet = read_packet([*paths, image_only])
    assert packet.coverage_issues[0].source_id == "source_3"
    assert packet.attachments[-1].pages[0].text == ""


@pytest.mark.parametrize("content", [b"not a PDF", b"%PDF-1.4\nbroken"])
def test_corrupt_pdf_is_operational_error(tmp_path, content):
    path = tmp_path / "SENSITIVE-filename.pdf"
    path.write_bytes(content)
    with pytest.raises(OperationalError) as error:
        read_packet([path])
    assert error.value.category == "input_error"
    assert "SENSITIVE" not in str(error.value)


def test_provided_form_is_read_completely():
    root = Path(__file__).resolve().parents[1]
    packet = read_packet(sorted(root.glob("*.pdf")))
    assert len(packet.sources) == 5
    assert sum(len(s.pages) for s in packet.sources) == 12
    assert packet.essential_issues == packet.optional_issues == packet.coverage_issues == []
    form = packet.form
    assert form.case_id == "PA-2025-847291"
    assert form.patient.date_of_birth == date(1952, 3, 15)
    assert form.patient.mrn is None
    assert form.request.cpt_codes == ["31629", "31632", "77012"]
    assert form.request.requested_date == date(2025, 12, 10)
    assert form.request.requester.name == "David Chen, MD"
    assert len(form.request.diagnoses) == 4
    assert "SUVmax 4.2" in form.clinical_justification
    assert "minimizing pneumothorax risk" in form.clinical_justification
    assert [r.page for r in form.field_references["clinical_justification"]] == [1, 2]
