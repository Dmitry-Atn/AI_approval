import io
import json
import os
from types import SimpleNamespace

import pytest
from reportlab.pdfgen import canvas

from ai_approval.models import Assessment, ClinicalSummary
from ai_approval.reader import read_packet


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Run paid live OpenAI verification tests (requires OPENAI_API_KEY)",
    )


def pytest_configure(config):
    if config.getoption("--run-live") and not os.environ.get("OPENAI_API_KEY", "").strip():
        raise pytest.UsageError("--run-live requires OPENAI_API_KEY in the environment")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-live"):
        skip = pytest.mark.skip(reason="Real API verification is opt-in; use --run-live")
        for item in items:
            if item.get_closest_marker("live"):
                item.add_marker(skip)


FORM_TEXT = """MEDICARE PRIOR AUTHORIZATION REQUEST
Form CMS-20034
Date Submitted: January 2, 2026
Tracking #: SYNTHETIC-123
SECTION 1: BENEFICIARY INFORMATION
Beneficiary Name: EXAMPLE, AVERY
Date of Birth: 04/03/1960
MRN: 000742
SECTION 2: REQUESTING PROVIDER INFORMATION
Provider Name: Riley Example, MD
Specialty: Pulmonology
NPI: 0012345678
Tax ID: 00-1234567
Practice Name: Example Practice
Address: 10 Example Street
City/State/ZIP: Example City, AA 00000
Phone: 000-000-0000
Fax: 000-000-0001
Contact Person: Example Coordinator
Email: example@example.invalid
SECTION 3: SERVICE/PROCEDURE REQUESTED
Procedure/Service: Navigated target biopsy
CPT Code(s):
00123 - First procedure description
01234 - Additional procedure description
ICD-10 Diagnosis:
R91.1 - Pulmonary nodule
Place of Service: Hospital outpatient
Facility: Example Hospital
Facility NPI: 0001234567
Requested DOS: February 3, 2026
SECTION 4: CLINICAL JUSTIFICATION
Investigate the suspicious target using tissue sampling.
The justification continues with the clinical rationale.
SECTION 5: ATTACHED DOCUMENTATION
Consultation note
"""
ATTACHMENT_TEXT = """Example Pulmonary Consultation
Patient: Avery Example
DOB: 1960-04-03
MRN: 000742
A suspicious peripheral target requires investigation.
The target measures 11 x 8 mm with a 5 mm solid component.
"""


@pytest.fixture
def pdf_factory(tmp_path):
    def create(filename, pages):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=(612, 792))
        for page in pages:
            text = pdf.beginText(40, 760)
            text.setFont("Helvetica", 9)
            text.setLeading(11)
            for line in page.splitlines():
                text.textLine(line)
            pdf.drawText(text)
            pdf.showPage()
        pdf.save()
        path.write_bytes(buffer.getvalue())
        return path

    return create


@pytest.fixture
def paths(pdf_factory):
    return [pdf_factory("request.pdf", [FORM_TEXT]), pdf_factory("note.pdf", [ATTACHMENT_TEXT])]


@pytest.fixture
def packet(paths):
    return read_packet(paths)


def assessment_data(packet):
    form_ref = {"source_id": packet.form_source_id, "page": 1}
    attachment_ref = {"source_id": packet.attachments[0].source_id, "page": 1}
    summary = ClinicalSummary.unassessed([]).model_dump(
        exclude={"nodule_dimensions_mm", "solid_component_mm"}
    )
    summary.update(
        {
            "finding": "Suspicious peripheral pulmonary nodule",
            "nodule_location": "Left upper lobe",
            "nodule_size": "11 x 8 mm",
            "nodule_measurements": {
                "overall": {"reported_size": "11 x 8 mm", "references": [attachment_ref]},
                "solid_component": {"reported_size": "5 mm", "references": [attachment_ref]},
            },
            "nodule_characteristics": ["Spiculated"],
            "fev1_percent": 75,
            "fev1_phase": "Pre-bronchodilator, percent predicted",
            "dlco_percent": 70,
            "coagulation_status": "Normal",
            "references": [attachment_ref],
        }
    )
    answer = {
        "verdict": "YES",
        "reason": "Documented support for this criterion.",
        "references": [form_ref, attachment_ref],
    }
    return {
        "patient_matches": [
            {
                "source_id": s.source_id,
                "verdict": "YES",
                "issue": "confirmed",
                "reason": "Name order, DOB and documented MRN support the match.",
                "references": [{"source_id": s.source_id, "page": 1}],
            }
            for s in packet.attachments
        ],
        "patient_mrns": [{"value": "000742", "references": [attachment_ref]}],
        "clinical": {
            "summary": summary,
            "criteria": {
                key: dict(answer)
                for key in (
                    "suspicious_nodule",
                    "tissue_sampling_recommended",
                    "procedure_appropriate",
                    "preliminary_workup_supports_proceeding",
                )
            },
            "manual_review_findings": [],
            "overall_rationale": "Documented findings support the requested target biopsy.",
        },
    }


class FakeClient:
    def __init__(self, data=None, *, error=None, status="completed"):
        self.responses = self
        self.data = data
        self.error = error
        self.status = status
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(status=self.status, output_parsed=self.data)


@pytest.fixture
def assessment(packet):
    return Assessment.model_validate(assessment_data(packet))


@pytest.fixture
def client(assessment):
    return FakeClient(assessment)


def response_body(data):
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(data), "annotations": []}],
            }
        ],
    }
