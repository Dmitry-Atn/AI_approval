import logging
import re
from datetime import datetime

from .models import CodeDescription, Form, Issue, Patient, Reference, Request, Requester, Source
from .observability import safe_source_id

logger = logging.getLogger(__name__)

HEADER = {
    "submitted": "Date Submitted",
    "type": "Request Type",
    "case_id": "Tracking #",
    "priority": "Priority",
}
PATIENT = {
    "name": "Beneficiary Name",
    "dob": "Date of Birth",
    "mbi": "Medicare ID (MBI)",
    "gender": "Gender",
    "address": "Address",
    "city": "City/State/ZIP",
    "phone": "Phone",
    "alt_phone": "Alt Phone",
    "mrn": "MRN",
    "mrn_long": "Medical Record Number",
}
PROVIDER = {
    "name": "Provider Name",
    "specialty": "Specialty",
    "npi": "NPI",
    "tax_id": "Tax ID",
    "practice": "Practice Name",
    "address": "Address",
    "city_state_zip": "City/State/ZIP",
    "phone": "Phone",
    "fax": "Fax",
    "contact_person": "Contact Person",
    "email": "Email",
}
SERVICE = {
    "procedure": "Procedure/Service",
    "cpt": "CPT Code(s)",
    "diagnoses": "ICD-10 Diagnosis",
    "place_of_service": "Place of Service",
    "facility": "Facility",
    "facility_npi": "Facility NPI",
    "requested_date": "Requested DOS",
}
SECTION = re.compile(r"SECTION\s+(\d+)\s*:\s*[^\n]*", re.I)


def label_pattern(label: str) -> str:
    return r"\s+".join(re.escape(word) for word in label.split())


def parse_form(source: Source) -> tuple[Form, list[Issue], list[Issue]]:
    logger.debug(
        "form.parsing_started source_id=%s pages=%d",
        safe_source_id(source.source_id),
        len(source.pages),
    )
    text = ""
    page_spans = []
    for page in source.pages:
        start = len(text)
        text += page.text + "\n"
        page_spans.append((start, len(text), page.number))
    sections = list(SECTION.finditer(text))
    bounds = {0: (0, sections[0].start() if sections else len(text))}
    for i, match in enumerate(sections):
        bounds[int(match[1])] = (
            match.end(),
            sections[i + 1].start() if i + 1 < len(sections) else len(text),
        )
    references = {}
    mrn_values = set()

    def refs(key: str, start: int, end: int):
        references[key] = [
            Reference(source_id=source.source_id, page=number)
            for p_start, p_end, number in page_spans
            if start < p_end and end > p_start
        ]

    def fields(section: int, labels: dict[str, str], prefix: str) -> dict[str, str | None]:
        start, end = bounds.get(section, (0, 0))
        pattern = re.compile(
            r"(?<!\w)(?:"
            + "|".join(
                f"(?P<{key}>{label_pattern(label)})"
                for key, label in sorted(labels.items(), key=lambda item: -len(item[1]))
            )
            + r")\s*:\s*",
            re.I,
        )
        matches = list(pattern.finditer(text, start, end))
        values = dict.fromkeys(labels)
        for i, match in enumerate(matches):
            value_end = matches[i + 1].start() if i + 1 < len(matches) else end
            value = text[match.end() : value_end].strip()
            if section == 1 and match.lastgroup in {"mrn", "mrn_long"} and value:
                mrn_values.add(" ".join(value.split()))
            values[match.lastgroup] = value or None
            refs(f"{prefix}{match.lastgroup}", match.start(), value_end)
        return values

    header = fields(0, HEADER, "")
    patient = fields(1, PATIENT, "patient.")
    provider = fields(2, PROVIDER, "request.requester.")
    service = fields(3, SERVICE, "request.")
    essential = []
    optional = []

    def issue(field: str, message: str):
        essential.append(
            Issue(code="invalid_field", field=field, source_id=source.source_id, message=message)
        )

    def normalized(value: str | None) -> str | None:
        return " ".join(value.split()) if value else None

    def parse_date(value: str | None, field: str):
        if not value:
            return None
        for fmt in ("%m/%d/%Y", "%B %d, %Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(normalized(value), fmt).date()
            except ValueError:
                continue
        issue(field, f"Invalid date format in {field}.")
        return None

    def pairs(value: str | None, field: str):
        if not value:
            return []
        matches = list(re.finditer(r"(?:^|\n)\s*([A-Za-z0-9.]+)\s*[-–—]\s*", value))
        entries = []
        if not matches or value[: matches[0].start()].strip():
            issue(field, f"Invalid code-description pair in {field}.")
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(value)
            description = normalized(value[match.end() : end])
            if description:
                entries.append(CodeDescription(code=match[1], description=description))
            else:
                issue(field, f"Missing code description in {field}.")
        return entries

    cpt = pairs(service["cpt"], "request.cpt_codes")
    diagnoses = pairs(service["diagnoses"], "request.diagnoses")
    justification = None
    if 4 in bounds:
        start, end = bounds[4]
        justification = normalized(text[start:end])
        refs("clinical_justification", start, end)
    request = Request(
        procedure=normalized(service["procedure"]),
        cpt_codes=[pair.code for pair in cpt],
        cpt_descriptions=cpt,
        diagnoses=diagnoses,
        requested_date=parse_date(service["requested_date"], "request.requested_date"),
        requester=Requester(**{key: normalized(value) for key, value in provider.items()}),
        facility=normalized(service["facility"]),
        facility_npi=normalized(service["facility_npi"]),
        place_of_service=normalized(service["place_of_service"]),
    )
    form = Form(
        case_id=normalized(header["case_id"]),
        patient=Patient(
            name=normalized(patient["name"]),
            date_of_birth=parse_date(patient["dob"], "patient.date_of_birth"),
            mrn=normalized(patient["mrn"] or patient["mrn_long"]),
        ),
        request=request,
        clinical_justification=justification,
        field_references=references,
    )
    if patient["mrn_long"] and not patient["mrn"]:
        form.field_references["patient.mrn"] = form.field_references.pop("patient.mrn_long")
    if len(mrn_values) > 1:
        form.patient.mrn = None
        essential.append(
            Issue(
                code="conflicting_mrn",
                field="patient.mrn",
                source_id=source.source_id,
                message="Conflicting MRN fields in the request form.",
            )
        )
    required = {
        "case_id": form.case_id,
        "patient.name": form.patient.name,
        "patient.date_of_birth": form.patient.date_of_birth,
        "request.requester.name": request.requester.name,
        "request.procedure": request.procedure,
        "request.cpt_codes": cpt,
        "request.diagnoses": diagnoses,
        "request.requested_date": request.requested_date,
        "request.facility": request.facility,
    }
    for field, value in required.items():
        logger.debug("form.field_checked field=%s present=%s", field, bool(value))
        if not value and not any(item.field == field for item in essential):
            issue(field, f"Missing essential field: {field}.")
    for field in PROVIDER:
        if field != "name" and not getattr(request.requester, field):
            optional.append(
                Issue(
                    code="missing_optional_provider",
                    source_id=source.source_id,
                    field=f"request.requester.{field}",
                    message=f"Missing optional provider field: {field}.",
                )
            )
    for item in essential + optional:
        logger.debug("form.validation_issue field=%s code=%s", item.field, item.code)
    logger.debug(
        "form.parsing_completed essential_issues=%d optional_issues=%d mrn_present=%s",
        len(essential),
        len(optional),
        bool(form.patient.mrn),
    )
    return form, essential, optional
