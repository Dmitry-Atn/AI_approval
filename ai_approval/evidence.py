import logging
import math
import re
from decimal import Decimal

from .models import MRNEvidence, NoduleMeasurements, NoduleSize, OperationalError, Packet, Reference
from .observability import reference_ids

logger = logging.getLogger(__name__)


def cited_text(packet: Packet, references: list[Reference]):
    # Literal evidence may cross adjacent cited pages, never gaps or document boundaries.
    for source in packet.sources:
        numbers = sorted({ref.page for ref in references if ref.source_id == source.source_id})
        text = ""
        previous = 0
        for number in numbers:
            page_text = source.pages[number - 1].text
            text = text + "\n" + page_text if previous == number - 1 else page_text
            yield text
            previous = number


MRN_LABEL = r"\b(?:MRN|Medical\s+Record\s+(?:Number|No\.?))\s*(?:#\s*)?:?\s*"


def validate_mrn_evidence(packet: Packet, evidence: list[MRNEvidence]):
    logger.debug("mrn.validation_started candidates=%d", len(evidence))
    for index, item in enumerate(evidence, 1):
        pattern = re.compile("(?i:" + MRN_LABEL + ")" + re.escape(item.value) + r"(?![\w./-])")
        if not any(pattern.search(text) for text in cited_text(packet, item.references)):
            logger.debug("mrn.validation_failed candidate=%d gate=mrn_not_supported", index)
            raise OperationalError(
                "invalid_response", "MRN is not supported by cited fields [mrn_not_supported]."
            )
        logger.debug(
            "mrn.evidence_confirmed candidate=%d refs=%s", index, reference_ids(item.references)
        )
    logger.debug("mrn.validation_completed candidates=%d", len(evidence))


def resolve_mrn(packet: Packet, evidence: list[MRNEvidence]) -> tuple[str | None, str | None]:
    values = {item.value for item in evidence}
    if packet.form and packet.form.patient.mrn:
        values.add(packet.form.patient.mrn)
    if len(values) > 1 or any(issue.code == "conflicting_mrn" for issue in packet.essential_issues):
        logger.debug("mrn.resolved state=conflicting distinct_values=%d", len(values))
        return None, "Conflicting documented MRNs require review; no identifier was selected."
    logger.debug(
        "mrn.resolved state=%s distinct_values=%d",
        "confirmed" if values else "undocumented",
        len(values),
    )
    return next(iter(values), None), None


SCALAR = r"(?:\d+(?:\.\d+)?|\.\d+)"
SIZE = re.compile(rf"\s*(?P<axes>{SCALAR}(?:\s*[x×]\s*{SCALAR}){{0,2}})\s*(?P<unit>mm|cm)\s*", re.I)


def invalid_measurement(code: str):
    logger.debug("measurement.validation_failed gate=%s", code)
    raise OperationalError("invalid_response", f"Invalid nodule measurement [{code}].")


def size_parts(size: NoduleSize):
    match = SIZE.fullmatch(size.reported_size)
    if match is None:
        invalid_measurement("nodule_measurement_format")
    return re.split(r"\s*[x×]\s*", match["axes"], flags=re.I), match["unit"].lower()


def dimensions_mm(size: NoduleSize | None) -> list[float] | None:
    if size is None:
        return None
    axes, unit = size_parts(size)
    scale = 10 if unit == "cm" else 1
    dimensions = [float(Decimal(axis) * scale) for axis in axes]
    if not all(math.isfinite(value) and value > 0 for value in dimensions):
        invalid_measurement("nodule_measurement_format")
    return dimensions


def validate_measurements(packet: Packet, measurements: NoduleMeasurements):
    logger.debug("measurement.validation_started")
    for role in type(measurements).model_fields:
        size = getattr(measurements, role)
        if size is None:
            logger.debug("measurement.checked role=%s state=undocumented", role)
            continue
        logger.debug("measurement.checking role=%s refs=%s", role, reference_ids(size.references))
        dimensions = dimensions_mm(size)
        if role == "solid_component" and len(dimensions) != 1:
            invalid_measurement("nodule_measurement_component_shape")
        axes, unit = size_parts(size)
        pattern = re.compile(
            r"(?<![\d.])"
            + r"\s*[x×]\s*".join(re.escape(axis) for axis in axes)
            + r"\s*"
            + unit
            + r"(?!\w)",
            re.I,
        )
        if not any(pattern.search(text) for text in cited_text(packet, size.references)):
            invalid_measurement("nodule_measurement_not_supported")
        logger.debug(
            "measurement.checked role=%s state=confirmed axes=%d refs=%s",
            role,
            len(dimensions),
            reference_ids(size.references),
        )
    logger.debug("measurement.validation_completed")
