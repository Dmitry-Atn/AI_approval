import logging

from .evidence import dimensions_mm, resolve_mrn
from .models import Assessment, CaseReport, ClinicalSummary, Form, Packet, Recommendation
from .observability import reference_ids, safe_source_id

logger = logging.getLogger(__name__)

IDENTITY_REASONS = {
    "conflicting_identity": "Attachment identity conflicts with the request patient.",
    "mixed_patients": "Attachment contains mixed-patient records.",
    "insufficient_identity": "Attachment lacks sufficient evidence to confirm the request patient.",
}


def decide(packet: Packet, assessment: Assessment | None) -> CaseReport:
    form = packet.form or Form()
    patient = form.patient.model_copy(deep=True)
    blockers = [i.message for i in packet.essential_issues + packet.coverage_issues]
    logger.debug(
        "decision.gate gate=essential_fields passed=%s issues=%d",
        not packet.essential_issues,
        len(packet.essential_issues),
    )
    logger.debug(
        "decision.gate gate=text_coverage passed=%s issues=%d",
        not packet.coverage_issues,
        len(packet.coverage_issues),
    )
    summary = ClinicalSummary.unassessed([])
    if packet.form is None:
        logger.debug("decision.gate gate=single_form passed=False clinical=unassessed")
        blockers.append(
            "Clinical findings are unassessed because one request form could not be identified."
        )
    else:
        logger.debug("decision.gate gate=single_form passed=True")
        if assessment is None:
            raise ValueError("Assessment required for an identifiable form")
        unmatched = [m for m in assessment.patient_matches if m.verdict == "NO"]
        logger.debug(
            "decision.gate gate=patient_identity passed=%s unconfirmed=%d",
            not unmatched,
            len(unmatched),
        )
        if unmatched:
            sources = {s.source_id: s.filename for s in packet.attachments}
            for match in unmatched:
                logger.debug(
                    "decision.blocker gate=patient_identity source_id=%s issue=%s",
                    safe_source_id(match.source_id),
                    match.issue,
                )
            # Categorical explanations cannot disclose another patient's model-generated details.
            blockers.extend(
                f"{match.source_id} ({sources[match.source_id]}): {IDENTITY_REASONS[match.issue]}"
                for match in unmatched
            )
            blockers.append(
                "Clinical findings are unassessed because patient identity is unconfirmed."
            )
        else:
            clinical = assessment.clinical
            patient.mrn, mrn_issue = resolve_mrn(packet, assessment.patient_mrns)
            if mrn_issue:
                blockers.append(mrn_issue)
            logger.debug("decision.gate gate=mrn_consistency passed=%s", mrn_issue is None)
            sizes = clinical.summary.nodule_measurements
            solid_dimensions = dimensions_mm(sizes.solid_component)
            summary = ClinicalSummary(
                **clinical.summary.model_dump(exclude={"nodule_measurements"}),
                nodule_dimensions_mm=dimensions_mm(sizes.overall),
                solid_component_mm=solid_dimensions[0] if solid_dimensions else None,
            )
            for size in (sizes.overall, sizes.solid_component):
                if size:
                    for reference in size.references:
                        if reference not in summary.references:
                            summary.references.append(reference.model_copy())
            blockers.extend(clinical.manual_review_findings)
            logger.debug(
                "decision.gate gate=manual_review_findings passed=%s findings=%d",
                not clinical.manual_review_findings,
                len(clinical.manual_review_findings),
            )
            logger.debug(
                "decision.informational_notes excluded_from_blockers=%d pending_work=%d",
                len(summary.review_notes),
                len(summary.pending_work),
            )
            for name in type(clinical.criteria).model_fields:
                answer = getattr(clinical.criteria, name)
                logger.debug(
                    "decision.gate gate=%s passed=%s verdict=%s refs=%s",
                    name,
                    answer.verdict == "YES",
                    answer.verdict,
                    reference_ids(answer.references),
                )
                if answer.verdict == "NO":
                    blockers.append(f"{name}: {answer.reason}")
    blockers = list(dict.fromkeys(blockers))
    summary.review_notes = list(dict.fromkeys([*summary.review_notes, *blockers]))
    status = "MANUAL_REVIEW" if blockers else "APPROVE"
    reason = " ".join(blockers) if blockers else assessment.clinical.overall_rationale
    logger.debug(
        "decision.selected status=%s blocking_findings=%d review_notes=%d",
        status,
        len(blockers),
        len(summary.review_notes),
    )
    return CaseReport(
        case_id=form.case_id,
        patient=patient,
        request=form.request.model_copy(deep=True),
        clinical_summary=summary,
        recommendation=Recommendation(status=status, reason=reason),
    )
