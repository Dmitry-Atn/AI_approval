import json
import logging
import re
from types import SimpleNamespace

import httpx
import pytest
from conftest import ATTACHMENT_TEXT, FORM_TEXT, FakeClient, assessment_data, response_body
from openai import OpenAI

from ai_approval.cli import main
from ai_approval.reader import read_packet

PREFIX = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z "
    r"(INFO|DEBUG|ERROR) run_id=([0-9a-f]{32}) (ai_approval\.[a-z_]+) (.+)$"
)


@pytest.mark.parametrize("level", [None, "DEBUG"])
def test_levels_correlation_and_lifecycle(paths, packet, capsys, level):
    args = [*map(str, paths)]
    if level:
        args = ["--log-level", level, *args]
    assert main(args, client=FakeClient(assessment_data(packet))) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["recommendation"]["status"] == "APPROVE"
    lines = err.splitlines()
    parsed = [PREFIX.fullmatch(line) for line in lines]
    assert all(parsed)
    assert len({match[2] for match in parsed}) == 1
    info_events = [match[4].split()[0] for match in parsed if match[1] == "INFO"]
    assert info_events == [
        "process.started",
        "input.reading_completed",
        "input.validation_completed",
        "assessment.started",
        "assessment.completed",
        "decision.completed",
        "output.completed",
        "completed",
    ]
    if level == "DEBUG":
        modules = {match[3] for match in parsed if match[1] == "DEBUG"}
        assert {
            "ai_approval.reader",
            "ai_approval.parser",
            "ai_approval.assessment",
            "ai_approval.evidence",
            "ai_approval.decision",
        } <= modules
    else:
        assert all(match[1] == "INFO" for match in parsed)


def test_debug_has_same_result_and_does_not_affect_later_info_run(paths, packet, capsys):
    assert (
        main(["--log-level", "DEBUG", *map(str, paths)], client=FakeClient(assessment_data(packet)))
        == 0
    )
    debug_out, debug_err = capsys.readouterr()
    assert main(list(map(str, paths)), client=FakeClient(assessment_data(packet))) == 0
    info_out, info_err = capsys.readouterr()
    assert json.loads(debug_out) == json.loads(info_out)
    assert " DEBUG " in debug_err and " DEBUG " not in info_err
    assert (
        PREFIX.fullmatch(debug_err.splitlines()[0])[2]
        != (PREFIX.fullmatch(info_err.splitlines()[0])[2])
    )


def test_logging_configuration_is_restored(paths, client, capsys):
    names = ["", "ai_approval", "openai", "pypdf", "httpx", "httpcore"]

    def snapshot():
        return {
            name: (
                logging.getLogger(name).handlers[:],
                logging.getLogger(name).level,
                logging.getLogger(name).propagate,
                logging.getLogger(name).disabled,
            )
            for name in names
        }

    before = snapshot()
    assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 0
    capsys.readouterr()
    assert snapshot() == before


def test_progress_is_visible_before_model_call_returns(paths, packet, capsys):
    class WatchingClient(FakeClient):
        def parse(self, **kwargs):
            self.before_model = capsys.readouterr().err
            return super().parse(**kwargs)

    client = WatchingClient(assessment_data(packet))
    assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 0
    out, after = capsys.readouterr()
    assert json.loads(out)["recommendation"]["status"] == "APPROVE"
    assert "assessment.started" in client.before_model
    assert "model.request model=" in client.before_model
    assert "model.response_received" not in client.before_model
    assert "model.response_received" in after
    assert "completed documents=" in after


def test_official_sdk_request_response_metadata_is_logged(paths, packet, capsys):
    requests = []
    data = assessment_data(packet)
    data["patient_matches"][0]["references"].append({"source_id": packet.form_source_id, "page": 1})
    notes = ["Routine evaluation pending; no clear barrier documented."]
    data["clinical"]["summary"]["review_notes"] = notes

    def handler(request):
        requests.append(json.loads(request.content))
        body = response_body(data)
        body["model"] = "gpt-test-snapshot"
        body["usage"] = {
            "input_tokens": 120,
            "output_tokens": 80,
            "total_tokens": 200,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        return httpx.Response(200, json=body, headers={"x-request-id": "req_test123"})

    with OpenAI(
        api_key="PRIVATE-API-KEY",
        max_retries=0,
        timeout=15,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert report["recommendation"]["status"] == "APPROVE"
    assert report["clinical_summary"]["nodule_size"] == "11 x 8 mm"
    assert "decision.informational_notes excluded_from_blockers=1" in err
    assert len(requests) == 1
    format = requests[0]["text"]["format"]
    assert format["type"] == "json_schema" and format["strict"] is True
    schema = format["schema"]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["AttachmentSource"]["enum"] == ["source_2"]
    assert schema["properties"]["patient_matches"]["minItems"] == 1
    assert schema["properties"]["patient_matches"]["maxItems"] == 1
    assert set(schema["$defs"]["NoduleMeasurements"]["properties"]) == {
        "overall",
        "solid_component",
    }
    assert "nodule_dimensions_mm" not in schema["$defs"]["AssessmentSummary"]["properties"]
    assert requests[0]["temperature"] == 0
    assert "model.request model=" in err
    assert "temperature=0 " in err
    assert re.search(r"schema_version=[0-9a-f]{16} instruction_version=[0-9a-f]{16}", err)
    assert "roles=developer,user tools=0 store=False truncation=disabled" in err
    assert "timeout_seconds=15 max_retries=0" in err
    assert "request_id=req_test123 status=completed model=gpt-test-snapshot" in err
    assert "input_tokens=120 output_tokens=80 total_tokens=200" in err
    assert "model.identity_verdict source_id=source_2 verdict=YES" in err
    assert "model.clinical_answer criterion=tissue_sampling_recommended verdict=YES" in err
    assert "PRIVATE-API-KEY" not in out + err


def test_untrusted_metadata_cannot_inject_lines_or_expose_keys(paths, packet, capsys, monkeypatch):
    class MetadataClient(FakeClient):
        max_retries = "PRIVATE-RETRIES"
        timeout = "PRIVATE-TIMEOUT"

        def parse(self, **kwargs):
            response = super().parse(**kwargs)
            response.model = "PRIVATE MODEL\nINJECTED"
            response._request_id = "req_PRIVATE\nINJECTED"
            response.usage = SimpleNamespace(
                input_tokens="PRIVATE-TOKENS", output_tokens=True, total_tokens=-1
            )
            return response

    monkeypatch.setenv("OPENAI_MODEL", "sk-PRIVATE-MODEL-KEY")
    client = MetadataClient(assessment_data(packet))
    assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["recommendation"]["status"] == "APPROVE"
    assert "PRIVATE" not in err and "INJECTED" not in err
    assert "model.request model=unavailable" in err
    assert "timeout_seconds=unavailable max_retries=unavailable" in err
    assert "request_id=unavailable status=completed model=unavailable" in err
    assert "input_tokens=unavailable output_tokens=unavailable total_tokens=unavailable" in err
    assert all(PREFIX.fullmatch(line) for line in err.splitlines())


def test_sdk_provider_error_logs_request_id_and_status_without_body(paths, capsys):
    def handler(request):
        return httpx.Response(
            401,
            headers={"x-request-id": "req_error123"},
            json={"error": {"message": "PRIVATE-PROVIDER-BODY", "type": "authentication_error"}},
        )

    with OpenAI(
        api_key="sk-PRIVATE-KEY",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        assert main(["--log-level", "DEBUG", *map(str, paths)], client=client) == 1
    out, err = capsys.readouterr()
    assert not out
    assert (
        "model.request_failed category=provider_error request_id=req_error123 status_code=401"
        in err
    )
    assert "PRIVATE" not in err


def test_debug_excludes_patient_data_filenames_and_model_text(pdf_factory, capsys, monkeypatch):
    markers = ["PRIVATE_PATIENT", "PRIVATE_MRN", "PRIVATE_CASE", "PRIVATE_FILENAME", "PRIVATE_TEXT"]
    form = FORM_TEXT.replace("EXAMPLE, AVERY", markers[0]).replace("000742", markers[1])
    form = form.replace("SYNTHETIC-123", markers[2])
    note = ATTACHMENT_TEXT.replace("Avery Example", markers[0]).replace("000742", markers[1])
    paths = [
        pdf_factory(f"{markers[3]}-form.pdf", [form]),
        pdf_factory(f"{markers[3]}-note.pdf", [note + "\n" + markers[4]]),
    ]
    packet = read_packet(paths)
    data = assessment_data(packet)
    data["patient_mrns"][0]["value"] = markers[1]
    data["patient_matches"][0]["reason"] = markers[4]
    data["clinical"]["overall_rationale"] = markers[4]
    for answer in data["clinical"]["criteria"].values():
        answer["reason"] = markers[4]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-PRIVATE-API-KEY")
    assert main(["--log-level", "DEBUG", *map(str, paths)], client=FakeClient(data)) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["patient"]["mrn"] == markers[1]
    for marker in [*markers, "sk-PRIVATE-API-KEY", "1960-04-03", "04/03/1960"]:
        assert marker not in err
    assert "Assess a prior authorization packet" not in err
    assert "Documented support for this criterion" not in err
