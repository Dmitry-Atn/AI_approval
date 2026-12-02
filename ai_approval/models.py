from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Number = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]
Verdict = Literal["YES", "NO"]


class OperationalError(Exception):
    """Only the fixed category and message are safe to display."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Reference(Model):
    source_id: Text
    page: Annotated[int, Field(ge=1, strict=True)]


class Page(Model):
    number: int
    text: str


class Source(Model):
    source_id: str
    filename: str
    pages: list[Page]
    titled_form: bool


class Issue(Model):
    code: str
    field: str | None = None
    source_id: str | None = None
    message: str


class CodeDescription(Model):
    code: Text
    description: Text


class Patient(Model):
    name: str | None = None
    date_of_birth: date | None = None
    mrn: Text | None = None

    @property
    def display_name(self) -> str | None:
        name = self.name
        if name and name.count(",") == 1:
            surname, given = (part.strip() for part in name.split(","))
            if surname and given:
                name = f"{given} {surname}"
        return name.title() if name and name.isupper() else name


class Requester(Model):
    name: str | None = None
    specialty: str | None = None
    npi: str | None = None
    tax_id: str | None = None
    practice: str | None = None
    address: str | None = None
    city_state_zip: str | None = None
    phone: str | None = None
    fax: str | None = None
    contact_person: str | None = None
    email: str | None = None


class Request(Model):
    procedure: str | None = None
    cpt_codes: list[str] = Field(default_factory=list)
    cpt_descriptions: list[CodeDescription] = Field(default_factory=list)
    diagnoses: list[CodeDescription] = Field(default_factory=list)
    requested_date: date | None = None
    requester: Requester = Field(default_factory=Requester)
    facility: str | None = None
    facility_npi: str | None = None
    place_of_service: str | None = None


class Form(Model):
    case_id: str | None = None
    patient: Patient = Field(default_factory=Patient)
    request: Request = Field(default_factory=Request)
    clinical_justification: str | None = None
    field_references: dict[str, list[Reference]] = Field(default_factory=dict)


class Packet(Model):
    sources: list[Source]
    form_source_id: str | None
    form: Form | None
    essential_issues: list[Issue]
    optional_issues: list[Issue]
    coverage_issues: list[Issue]

    @property
    def attachments(self) -> list[Source]:
        return [s for s in self.sources if s.source_id != self.form_source_id]


class PatientMatch(Model):
    source_id: Text
    verdict: Verdict
    issue: Literal["confirmed", "conflicting_identity", "mixed_patients", "insufficient_identity"]
    reason: Text
    references: list[Reference] = Field(
        description=(
            "Cite the attachment identified by source_id. The request form may also be cited "
            "for comparison. Do not cite unrelated attachments. "
            "YES requires an attachment citation."
        )
    )


class MRNEvidence(Model):
    value: Text = Field(description="Exact string explicitly labelled MRN/Medical Record Number.")
    references: Annotated[list[Reference], Field(min_length=1)]


class Answer(Model):
    verdict: Verdict
    reason: Text
    references: list[Reference]


class Criteria(Model):
    suspicious_nodule: Answer
    tissue_sampling_recommended: Answer
    procedure_appropriate: Answer = Field(
        description=(
            "Judge the exact service in assessment_target.requested_procedure against the clinical "
            "evidence. Do not substitute a different service recommended in an attachment. "
            "Unrelated services or an unclear link require NO, even when the recommended "
            "alternative is appropriate. Explain the requested-service comparison in reason."
        )
    )
    preliminary_workup_supports_proceeding: Answer


class RiskEstimate(Model):
    model: Text
    percent: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]


class Measurement(Model):
    label: Text
    value: Number
    unit: str | None
    phase: str | None
    references: list[Reference]


class NoduleSize(Model):
    reported_size: Text = Field(
        description=(
            "Quote only the documented size expression, including its mm or cm unit. "
            "Use one to three overall axes joined by x, or a single component diameter. "
            "Do not append component sizes to the overall axes or invent an undocumented axis."
        )
    )
    references: Annotated[list[Reference], Field(min_length=1)]


class NoduleMeasurements(Model):
    overall: NoduleSize | None = Field(
        description="Whole target nodule size only. Exclude solid/ground-glass component sizes."
    )
    solid_component: NoduleSize | None = Field(
        description="Separately documented solid-component diameter only; null if unknown."
    )


class ClinicalFindings(Model):
    finding: str | None
    nodule_location: str | None
    nodule_size: str | None
    nodule_characteristics: list[str]
    lung_rads: str | None
    pet_ct_result: str | None
    suv_max: Number | None
    malignancy_risk: list[RiskEstimate]
    fev1_percent: Number | None
    fev1_phase: str | None
    dlco_percent: Number | None
    coagulation_status: str | None
    laboratory_findings: list[Measurement]
    procedure_rationale: str | None
    pending_work: list[str]
    review_notes: list[Text] = Field(
        description=(
            "Informational observations for the reviewer, including nonblocking pending work. "
            "Notes alone do not require MANUAL_REVIEW. Put actual blockers in "
            "clinical.manual_review_findings and answer any unsupported criterion NO."
        )
    )
    references: list[Reference]


class AssessmentSummary(ClinicalFindings):
    nodule_measurements: NoduleMeasurements


class ClinicalSummary(ClinicalFindings):
    nodule_dimensions_mm: list[Number] | None
    solid_component_mm: Number | None

    @classmethod
    def unassessed(cls, notes: list[str]) -> ClinicalSummary:
        return cls(
            finding=None,
            nodule_location=None,
            nodule_size=None,
            nodule_dimensions_mm=None,
            solid_component_mm=None,
            nodule_characteristics=[],
            lung_rads=None,
            pet_ct_result=None,
            suv_max=None,
            malignancy_risk=[],
            fev1_percent=None,
            fev1_phase=None,
            dlco_percent=None,
            coagulation_status=None,
            laboratory_findings=[],
            procedure_rationale=None,
            pending_work=[],
            review_notes=notes,
            references=[],
        )


class ClinicalAssessment(Model):
    summary: AssessmentSummary
    criteria: Criteria
    manual_review_findings: list[Text] = Field(
        description=(
            "Only findings that require MANUAL_REVIEW: material missing evidence, contradictions, "
            "an unclear procedure link, or a clear barrier. Exclude routine pending work that "
            "is not a clear barrier and positive/informational observations. Empty when none."
        )
    )
    overall_rationale: Text


class Assessment(Model):
    patient_matches: list[PatientMatch]
    patient_mrns: list[MRNEvidence] = Field(
        description=(
            "All explicitly documented MRNs for the request patient, with source/page evidence. "
            "Use only the form and confirmed attachments. Never derive an MRN from a tracking "
            "number, Medicare ID or another identifier. Empty if identity is unconfirmed or "
            "none is documented. Preserve leading zeros and distinct conflicting values."
        )
    )
    clinical: ClinicalAssessment | None


class Recommendation(Model):
    status: Literal["APPROVE", "MANUAL_REVIEW"]
    reason: Text


class ReportPatient(Model):
    name: str | None
    date_of_birth: date | None
    mrn: Text | None


class ReportRequest(Model):
    procedure: str | None
    cpt_codes: list[str]
    requested_date: date | None


class ReportClinicalSummary(Model):
    finding: str | None
    nodule_size: str | None
    lung_rads: str | None
    suv_max: Number | None
    fev1_percent: Number | None
    dlco_percent: Number | None
    coagulation_status: str | None


class Report(Model):
    case_id: str | None
    patient: ReportPatient
    request: ReportRequest
    clinical_summary: ReportClinicalSummary
    recommendation: Recommendation


class CaseReport(Model):
    case_id: str | None
    patient: Patient
    request: Request
    clinical_summary: ClinicalSummary
    recommendation: Recommendation

    def to_report(self) -> Report:
        summary = self.clinical_summary
        nodule_size = None
        if summary.nodule_dimensions_mm:
            axes = [
                str(int(axis)) if axis.is_integer() else str(axis)
                for axis in summary.nodule_dimensions_mm
            ]
            nodule_size = " x ".join(axes) + " mm"
        return Report(
            case_id=self.case_id,
            patient=ReportPatient(
                name=self.patient.display_name,
                date_of_birth=self.patient.date_of_birth,
                mrn=self.patient.mrn,
            ),
            request=ReportRequest(
                procedure=self.request.procedure,
                cpt_codes=self.request.cpt_codes.copy(),
                requested_date=self.request.requested_date,
            ),
            clinical_summary=ReportClinicalSummary(
                finding=summary.finding,
                nodule_size=nodule_size,
                lung_rads=summary.lung_rads,
                suv_max=summary.suv_max,
                fev1_percent=summary.fev1_percent,
                dlco_percent=summary.dlco_percent,
                coagulation_status=summary.coagulation_status,
            ),
            recommendation=self.recommendation.model_copy(),
        )
