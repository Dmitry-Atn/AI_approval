import copy
import json

import httpx
import pytest
from conftest import ATTACHMENT_TEXT, FORM_TEXT, FakeClient, assessment_data, response_body
from openai import APIConnectionError, BadRequestError, OpenAI
from pydantic import ValidationError

from ai_approval.assessment import INSTRUCTIONS, assess_packet, packet_data, response_format_for
from ai_approval.models import Assessment, OperationalError
from ai_approval.reader import read_packet


def test_one_call_with_all_sources_and_fixed_instructions(packet, client, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "configured-model")
    result = assess_packet(packet, client=client)
    assert result.clinical is not None
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "configured-model"
    assert call["temperature"] == 0
    assert "top_p" not in call
    assert call["tools"] == [] and call["store"] is False
    assert call["truncation"] == "disabled"
    assert issubclass(call["text_format"], Assessment)
    assert call["input"][0] == {"role": "developer", "content": INSTRUCTIONS}
    assert "Avery" not in INSTRUCTIONS and "11 x 8" not in INSTRUCTIONS
    assert call["input"][1]["role"] == "user"
    data = json.loads(call["input"][1]["content"])
    assert data == packet_data(packet)
    assert data["parsed_request"]["clinical_justification"]
    for original, sent in zip(packet.attachments, data["attachments"], strict=True):
        assert sent["filename"] == original.filename
        assert sent["source_id"] == original.source_id
        assert sent["pages"] == [p.model_dump() for p in original.pages]


@pytest.mark.parametrize(
    "issue", ["conflicting_identity", "mixed_patients", "insufficient_identity"]
)
def test_unconfirmed_patient_one_call_no_clinical_assessment(packet, issue):
    data = assessment_data(packet)
    data["patient_matches"][0].update(verdict="NO", issue=issue, reason="Identity not confirmed.")
    data["clinical"] = None
    data["patient_mrns"] = []
    client = FakeClient(data)
    assert assess_packet(packet, client=client).clinical is None
    assert len(client.calls) == 1


@pytest.mark.parametrize("verdict", ["YES", "NO"])
def test_identity_comparison_can_cite_form_and_attachment(packet, verdict):
    data = assessment_data(packet)
    data["patient_matches"][0]["references"].insert(
        0, {"source_id": packet.form_source_id, "page": 1}
    )
    if verdict == "NO":
        data["patient_matches"][0].update(verdict="NO", issue="conflicting_identity")
        data["clinical"] = None
        data["patient_mrns"] = []
    result = assess_packet(packet, client=FakeClient(data))
    assert result.patient_matches[0].verdict == verdict
    assert (result.clinical is not None) == (verdict == "YES")


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_match",
        "duplicate_match",
        "unknown_match",
        "wrong_page",
        "unknown_reference",
        "identity_clinical",
        "matched_no_clinical",
        "missing_criterion",
        "extra_criterion",
        "uncited_yes",
        "bad_verdict",
        "wrong_identity_reference",
        "inconsistent_identity",
        "non_numeric",
        "extra_status",
        "blank_reason",
    ],
)
def test_malformed_response_is_operational_error(packet, mutation):
    data = assessment_data(packet)
    match = data["patient_matches"][0]
    clinical = data["clinical"]
    if mutation == "missing_match":
        data["patient_matches"] = []
    elif mutation == "duplicate_match":
        data["patient_matches"].append(copy.deepcopy(match))
    elif mutation == "unknown_match":
        match["source_id"] = "unknown"
    elif mutation == "wrong_page":
        clinical["summary"]["references"][0]["page"] = 999
    elif mutation == "unknown_reference":
        clinical["criteria"]["suspicious_nodule"]["references"][0]["source_id"] = "unknown"
    elif mutation == "identity_clinical":
        match.update(verdict="NO", issue="conflicting_identity")
    elif mutation == "matched_no_clinical":
        data["clinical"] = None
    elif mutation == "missing_criterion":
        del clinical["criteria"]["tissue_sampling_recommended"]
    elif mutation == "extra_criterion":
        clinical["criteria"]["invented"] = clinical["criteria"]["suspicious_nodule"]
    elif mutation == "uncited_yes":
        clinical["criteria"]["suspicious_nodule"]["references"] = []
    elif mutation == "bad_verdict":
        match["verdict"] = "maybe"
    elif mutation == "wrong_identity_reference":
        match["references"][0]["source_id"] = packet.form_source_id
    elif mutation == "inconsistent_identity":
        match["issue"] = "mixed_patients"
    elif mutation == "non_numeric":
        clinical["summary"]["fev1_percent"] = "seventy five"
    elif mutation == "extra_status":
        data["status"] = "APPROVE"
    elif mutation == "blank_reason":
        clinical["overall_rationale"] = "   "
    client = FakeClient(data)
    with pytest.raises(OperationalError) as error:
        assess_packet(packet, client=client)
    assert error.value.category == "invalid_response"
    expected_codes = {
        "missing_match": "attachment_verdict_coverage",
        "duplicate_match": "attachment_verdict_coverage",
        "unknown_match": "attachment_verdict_coverage",
        "wrong_page": "reference_page_bounds",
        "unknown_reference": "unknown_reference_source",
        "identity_clinical": "identity_clinical_mismatch",
        "matched_no_clinical": "identity_clinical_mismatch",
        "uncited_yes": "clinical_yes_not_cited",
        "wrong_identity_reference": "identity_attachment_not_cited",
        "inconsistent_identity": "identity_verdict_inconsistent",
    }
    assert expected_codes.get(mutation, "schema_validation") in str(error.value)
    assert len(client.calls) == 1


def test_identity_cannot_cite_an_unrelated_attachment(packet):
    packet = packet.model_copy(deep=True)
    unrelated = packet.attachments[0].model_copy(update={"source_id": "source_3"})
    packet.sources.append(unrelated)
    data = assessment_data(packet)
    data["patient_matches"][0]["references"].append({"source_id": "source_3", "page": 1})
    with pytest.raises(OperationalError, match="identity_reference_scope"):
        assess_packet(packet, client=FakeClient(data))


@pytest.mark.parametrize("location", ["known_field", "extra_field"])
def test_schema_diagnostic_never_contains_model_values_or_unknown_keys(packet, location):
    data = assessment_data(packet)
    marker = "PRIVATE-PATIENT-IDENTIFIER"
    if location == "known_field":
        data["clinical"]["summary"]["fev1_percent"] = marker
        field = "clinical.summary.fev1_percent"
    else:
        data[marker] = marker
        field = "assessment"
    with pytest.raises(OperationalError) as error:
        assess_packet(packet, client=FakeClient(data))
    assert f"schema_validation; field={field}" in str(error.value)
    assert marker not in str(error.value)


def test_parse_failure_diagnostic_is_safe(packet):
    with pytest.raises(OperationalError, match="response_parse_failure") as error:
        assess_packet(packet, client=FakeClient(error=ValueError("PRIVATE-RAW-EXCEPTION")))
    assert "PRIVATE-RAW-EXCEPTION" not in str(error.value)


@pytest.mark.parametrize("status,data", [("incomplete", {}), ("completed", None)])
def test_refused_or_incomplete(packet, status, data):
    with pytest.raises(OperationalError, match="refused or did not complete"):
        assess_packet(packet, client=FakeClient(data, status=status))


def test_size_limit_never_drops_content_or_calls_provider(packet, client, monkeypatch):
    monkeypatch.setenv("AI_APPROVAL_MAX_INPUT_BYTES", "100")
    with pytest.raises(OperationalError) as error:
        assess_packet(packet, client=client)
    assert error.value.category == "input_too_large"
    assert client.calls == []


@pytest.mark.parametrize("limit", ["zero", "0", "-1"])
def test_invalid_size_configuration(packet, client, monkeypatch, limit):
    monkeypatch.setenv("AI_APPROVAL_MAX_INPUT_BYTES", limit)
    with pytest.raises(OperationalError) as error:
        assess_packet(packet, client=client)
    assert error.value.category == "configuration_error"
    assert not client.calls


def test_missing_api_key_is_clear_error(packet, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(OperationalError, match="OPENAI_API_KEY is required"):
        assess_packet(packet)


def test_context_limit_and_provider_failure_are_sanitized(packet):
    request = httpx.Request("POST", "https://example.invalid")
    errors = [
        (
            BadRequestError(
                "SENSITIVE-RAW",
                response=httpx.Response(400, request=request),
                body={"code": "context_length_exceeded"},
            ),
            "input_too_large",
        ),
        (APIConnectionError(message="SENSITIVE-RAW", request=request), "provider_error"),
    ]
    for error, category in errors:
        with pytest.raises(OperationalError) as result:
            assess_packet(packet, client=FakeClient(error=error))
        assert result.value.category == category
        assert "SENSITIVE" not in str(result.value)


def test_owned_client_uses_public_api_and_bounded_retries(packet, monkeypatch):
    import ai_approval.assessment as module

    settings = {}
    client = FakeClient(assessment_data(packet))
    client.close = lambda: settings.update(closed=True)

    def factory(**kwargs):
        settings.update(kwargs)
        return client

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-api-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://untrusted.invalid")
    monkeypatch.setattr(module, "OpenAI", factory)
    assert assess_packet(packet).clinical is not None
    assert settings["base_url"] == "https://api.openai.com/v1"
    assert settings["max_retries"] == 2
    assert settings["timeout"] == 60
    assert settings["closed"] is True


@pytest.mark.parametrize(
    "ids",
    [(), ("source_2", "source_3")],
)
def test_schema_bounds_identity_ids_and_count(ids):
    response_format = response_format_for(ids)
    schema = response_format.model_json_schema()
    matches = schema["properties"]["patient_matches"]
    assert matches["minItems"] == matches["maxItems"] == len(ids)
    if ids:
        assert schema["$defs"]["AttachmentSource"]["enum"] == list(ids)
        assert "source_1" not in schema["$defs"]["AttachmentSource"]["enum"]
    data = {"patient_matches": [], "patient_mrns": [], "clinical": None}
    if ids:
        with pytest.raises(ValidationError):
            response_format.model_validate(data)
    else:
        assert response_format.model_validate(data).patient_matches == []


def test_duplicate_id_with_correct_count_is_still_rejected_by_sdk_path(pdf_factory):
    packet = read_packet(
        [
            pdf_factory("form.pdf", [FORM_TEXT]),
            pdf_factory("note1.pdf", [ATTACHMENT_TEXT]),
            pdf_factory("note2.pdf", [ATTACHMENT_TEXT]),
        ]
    )
    data = assessment_data(packet)
    data["patient_matches"][1] = copy.deepcopy(data["patient_matches"][0])
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=response_body(data))

    with OpenAI(
        api_key="fake",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        with pytest.raises(OperationalError) as error:
            assess_packet(packet, client=client)
    assert "expected=2 returned=2 missing=1 unexpected=0 duplicates=1 form_entries=0" in str(
        error.value
    )
    assert len(calls) == 1


@pytest.mark.parametrize("variant", ["wrong_type", "form_verdict", "refusal"])
def test_sdk_rejects_invalid_or_refused_response_safely(packet, variant):
    data = assessment_data(packet)
    code = "schema_validation"
    if variant == "wrong_type":
        data["clinical"]["summary"]["fev1_percent"] = "PRIVATE-MODEL-VALUE"
    elif variant == "form_verdict":
        data["patient_matches"][0]["source_id"] = packet.form_source_id
    body = response_body(data)
    if variant == "refusal":
        body["output"][0]["content"] = [{"type": "refusal", "refusal": "PRIVATE-REFUSAL"}]
        code = "response_not_completed_or_refused"

    def handler(request):
        return httpx.Response(200, json=body)

    with OpenAI(
        api_key="fake",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ) as client:
        with pytest.raises(OperationalError, match=code) as error:
            assess_packet(packet, client=client)
    assert "PRIVATE" not in str(error.value)
    if variant == "wrong_type":
        assert "field=clinical.summary.fev1_percent" in str(error.value)
