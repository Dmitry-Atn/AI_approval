import json

import pytest
from conftest import FakeClient, assessment_data

from ai_approval.assessment import assess_packet
from ai_approval.cli import main
from ai_approval.decision import decide
from ai_approval.models import Assessment, Issue, OperationalError, Page


def test_nonblocking_notes_do_not_veto_approval(paths, packet, capsys):
    data = assessment_data(packet)
    notes = [
        "Pre-procedure EKG and anesthesia evaluation are pending but are not clear barriers.",
        "The documentation supports proceeding with the planned biopsy.",
    ]
    data["clinical"]["summary"]["review_notes"] = notes
    data["clinical"]["summary"]["pending_work"] = ["EKG pending", "Anesthesia visit scheduled"]
    client = FakeClient(data)
    assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["recommendation"]["status"] == "APPROVE"
    assert report["recommendation"]["reason"] == data["clinical"]["overall_rationale"]
    case = decide(packet, Assessment.model_validate(data))
    assert case.to_report().model_dump(mode="json") == report
    assert case.clinical_summary.review_notes == notes
    assert case.clinical_summary.pending_work == [
        "EKG pending",
        "Anesthesia visit scheduled",
    ]
    assert "decision.informational_notes excluded_from_blockers=2 pending_work=2" in err
    assert "decision.selected status=APPROVE blocking_findings=0" in err
    assert all(note not in err for note in notes)


@pytest.mark.parametrize(
    "blocker",
    [
        "finding",
        "suspicious_nodule",
        "tissue_sampling_recommended",
        "procedure_appropriate",
        "preliminary_workup_supports_proceeding",
        "essential_field",
        "coverage",
    ],
)
def test_nonblocking_notes_do_not_hide_real_blockers(packet, blocker):
    packet = packet.model_copy(deep=True)
    data = assessment_data(packet)
    observation = "Scheduled evaluation is not a clear barrier."
    reason = "An unresolved safety question requires review before proceeding."
    data["clinical"]["summary"]["review_notes"] = [observation]
    if blocker == "finding":
        data["clinical"]["manual_review_findings"] = [reason]
    elif blocker in data["clinical"]["criteria"]:
        data["clinical"]["criteria"][blocker].update(verdict="NO", reason=reason)
    elif blocker == "essential_field":
        packet.essential_issues.append(Issue(code="invalid_field", message=reason))
    else:
        packet.coverage_issues.append(Issue(code="unreadable_page", message=reason))
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.recommendation.status == "MANUAL_REVIEW"
    assert reason in report.recommendation.reason
    assert observation not in report.recommendation.reason
    assert observation in report.clinical_summary.review_notes
    assert reason in " ".join(report.clinical_summary.review_notes)


@pytest.mark.parametrize(
    "overall,solid,expected,expected_size",
    [
        ("24 x 17 mm", "9 mm", [24.0, 17.0], "24 x 17 mm"),
        ("24 × 17 × 9 mm", "9 mm", [24.0, 17.0, 9.0], "24 x 17 x 9 mm"),
        ("24 mm", "9 mm", [24.0], "24 mm"),
        ("2.4 x 1.7 cm", "0.9 cm", [24.0, 17.0], "24 x 17 mm"),
        ("2.45 x 1.75 cm", "0.9 cm", [24.5, 17.5], "24.5 x 17.5 mm"),
        ("24 x\n17 mm", "9 mm", [24.0, 17.0], "24 x 17 mm"),
    ],
)
def test_overall_dimensions_exclude_component_measurement(
    packet, overall, solid, expected, expected_size
):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[
        0
    ].text += f"\nOverall target: {overall}; solid component: {solid}.\n"
    data = assessment_data(packet)
    summary = data["clinical"]["summary"]
    summary["nodule_size"] = f"Overall target {overall}, solid component {solid}"
    ref = {"source_id": packet.attachments[0].source_id, "page": 1}
    summary["nodule_measurements"] = {
        "overall": {"reported_size": overall, "references": [ref]},
        "solid_component": {"reported_size": solid, "references": [ref]},
    }
    client = FakeClient(data)
    before = json.dumps(data)
    report = decide(packet, assess_packet(packet, client=client))
    assert report.clinical_summary.nodule_dimensions_mm == expected
    assert report.clinical_summary.solid_component_mm == 9
    assert report.clinical_summary.nodule_size == summary["nodule_size"]
    assert report.to_report().clinical_summary.nodule_size == expected_size
    assert json.dumps(data) == before
    assert len(client.calls) == 1


def test_overall_size_can_span_physical_pages(packet):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[0].text += "\nOverall target: 24 x"
    packet.attachments[0].pages.append(Page(number=2, text="17 mm. Solid component: 9 mm."))
    data = assessment_data(packet)
    source_id = packet.attachments[0].source_id
    data["clinical"]["summary"]["nodule_measurements"] = {
        "overall": {
            "reported_size": "24 x 17 mm",
            "references": [
                {"source_id": source_id, "page": 1},
                {"source_id": source_id, "page": 2},
            ],
        },
        "solid_component": {
            "reported_size": "9 mm",
            "references": [{"source_id": source_id, "page": 2}],
        },
    }
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.clinical_summary.nodule_dimensions_mm == [24, 17]
    assert report.clinical_summary.solid_component_mm == 9


def test_unreported_overall_dimensions_remain_null(packet):
    data = assessment_data(packet)
    ref = {"source_id": packet.attachments[0].source_id, "page": 1}
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[0].text += "\nSolid component: 5 mm."
    data["clinical"]["summary"]["nodule_measurements"] = {
        "overall": None,
        "solid_component": {"reported_size": "5 mm", "references": [ref]},
    }
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert report.clinical_summary.nodule_dimensions_mm is None
    assert report.clinical_summary.solid_component_mm == 5
    assert report.to_report().clinical_summary.nodule_size is None


@pytest.mark.parametrize("bad_size", ["11 x 8 x 5 mm", "1 x 8 mm", "11 x 8 mm and 5 mm"])
def test_invented_or_combined_dimensions_preserve_previous_report(
    paths, packet, tmp_path, capsys, bad_size
):
    data = assessment_data(packet)
    data["clinical"]["summary"]["nodule_measurements"]["overall"]["reported_size"] = bad_size
    output = tmp_path / "previous.json"
    output.write_text("previous", encoding="utf-8")
    assert main(["--output", str(output), *map(str, paths)], client=FakeClient(data)) == 1
    out, err = capsys.readouterr()
    assert not out and "nodule_measurement" in err
    assert output.read_text() == "previous"
    assert bad_size not in err


def test_uncited_size_is_invalid(packet):
    data = assessment_data(packet)
    data["clinical"]["summary"]["nodule_measurements"]["overall"]["references"] = []
    with pytest.raises(OperationalError, match="schema_validation"):
        assess_packet(packet, client=FakeClient(data))


def test_measurement_on_uncited_intervening_page_is_invalid(packet):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages.extend(
        [Page(number=2, text="Overall target 24 x 17 mm."), Page(number=3, text="Final note.")]
    )
    data = assessment_data(packet)
    source_id = packet.attachments[0].source_id
    data["clinical"]["summary"]["nodule_measurements"]["overall"] = {
        "reported_size": "24 x 17 mm",
        "references": [{"source_id": source_id, "page": 1}, {"source_id": source_id, "page": 3}],
    }
    with pytest.raises(OperationalError, match="nodule_measurement_not_supported"):
        assess_packet(packet, client=FakeClient(data))


def test_solid_component_requires_a_single_diameter(packet):
    packet = packet.model_copy(deep=True)
    packet.attachments[0].pages[0].text += "\nSolid component: 5 x 4 mm."
    data = assessment_data(packet)
    data["clinical"]["summary"]["nodule_measurements"]["solid_component"]["reported_size"] = (
        "5 x 4 mm"
    )
    with pytest.raises(OperationalError, match="nodule_measurement_component_shape"):
        assess_packet(packet, client=FakeClient(data))


def test_measurement_citations_are_retained_in_report(packet):
    data = assessment_data(packet)
    data["clinical"]["summary"]["references"] = []
    report = decide(packet, assess_packet(packet, client=FakeClient(data)))
    assert [ref.model_dump() for ref in report.clinical_summary.references] == [
        {"source_id": packet.attachments[0].source_id, "page": 1}
    ]
