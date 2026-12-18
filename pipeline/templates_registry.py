"""
pipeline/templates_registry.py: Registry of scrubbed clinic .docx templates & doctor signature profiles.

Maps each template ID -> workspace templates/<file>.docx, exact section order, ROS defaults,
and doctor signature block so every generated document matches clinic formatting 100% without
leaking mismatched signatures or stale sample patient PHI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

TEMPLATES_DIR = Path("templates")


@dataclass(frozen=True)
class DoctorSignature:
    doctor_id: str
    name_line: str
    credential_line: str
    dictation_initials: str
    proofread_line: str = "Dictated but not proofread"


DOCTOR_SIGNATURES: Dict[str, DoctorSignature] = {
    "DC-22089": DoctorSignature(
        doctor_id="DC-22089",
        name_line="Thomas F. Roush, M.D.",
        credential_line="Spine Surgeon",
        dictation_initials="TFR/pmt",
        proofread_line="Dictated but not proofread",
    ),
    "DC-22380": DoctorSignature(
        doctor_id="DC-22380",
        name_line="Jason M. Highsmith, M.D., FACS",
        credential_line="Board Certified in Neurological Surgery",
        dictation_initials="JMH/pmt",
        proofread_line="Dictated but not proofread",
    ),
    "DC-22248": DoctorSignature(
        doctor_id="DC-22248",
        name_line="Attending Physician",
        credential_line="",
        dictation_initials="DA/pmt",
        proofread_line="Dictated but not proofread",
    ),
}

ROS_13_SYSTEM_DEFAULTS: Dict[str, str] = {
    "Constitutional": "The patient denies weight loss, weakness, or fatigue.",
    "Skin": "The patient denies rashes, pruritus, lesions, or bruising.",
    "Head": "The patient denies dizziness.",
    "Eyes": "The patient denies change in visual fields, photophobia, diplopia, inflammation, discharge, or glasses.",
    "Ear, Nose, and Throat": "Ears, the patient denies any hearing changes, tinnitus, pain, or discharge.  Nose, the patient denies sinus problems, nosebleeds or obstructive polyps.  Throat, the patient denies inflammation, lesions, discharge, or hoarseness.  Mouth, the patient denies any dentures, lesions, or discharge.",
    "Respiratory": "The patient denies shortness of breath, wheezing, cough, or hemoptysis.",
    "Cardiovascular": "The patient denies chest pain.",
    "Gastrointestinal": "The patient denies nausea, vomiting, or diarrhea.",
    "Genitourinary": "The patient denies any urination or sexual dysfunction.",
    "Endocrine": "The patient denies polyphagia, polydipsia, polyuria, thyroid problems, glycosuria, or hormone therapy.",
    "Musculoskeletal": "Significant as in HPI.",
    "Hematologic": "The patient denies anemia, bleeding tendencies, bruising easily.",
    "Psychiatric": "The patient denies any memory changes.",
}

ROS_COLUMNA_FOLLOWUP_DEFAULTS: Dict[str, str] = {
    "General": "Negative for depression, dizziness, chills, fevers or sweats.",
    "Musculoskeletal": "Significant as in HPI.",
    "Genitourinary": "Denies blood in urine, frequent urination, or lack of bowel or bladder control.  Denies any sexual dysfunction.",
    "Skin": "Denies bruising easily, itching or rashes.",
    "Gastrointestinal": "Denies nausea, vomiting or indigestion.",
    "Cardiovascular": "Denies chest pain.",
    "HEENT": "Denies blurry vision, bleeding gums, double vision, earaches or hoarseness.",
}

ROS_COLUMNA_NEW_PATIENT_DEFAULTS: Dict[str, str] = {
    **ROS_13_SYSTEM_DEFAULTS,
    "Neurologic": "No lymphadenopathy.",
}
# Ensure order places Neurologic right before Psychiatric
_ORDERED_COLUMNA_NP_ROS = {
    k: ROS_COLUMNA_NEW_PATIENT_DEFAULTS[k]
    for k in [
        "Constitutional", "Skin", "Head", "Eyes", "Ear, Nose, and Throat",
        "Respiratory", "Cardiovascular", "Gastrointestinal", "Genitourinary",
        "Endocrine", "Musculoskeletal", "Hematologic", "Neurologic", "Psychiatric",
    ]
}


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    display_name: str
    filename: str
    title: str
    kind: str  # "clinical_note" | "cost_letter"
    sections: List[str]
    assessment_heading: str = "Diagnostic Assessment"
    ros_defaults: Dict[str, str] = field(default_factory=dict)
    default_pe: str = ""
    default_doctor_id: str = "DC-22380"

    def path(self, templates_dir: Path = TEMPLATES_DIR) -> Path:
        return templates_dir / self.filename


TEMPLATES: Dict[str, TemplateSpec] = {
    "connecticut_followup_tel": TemplateSpec(
        template_id="connecticut_followup_tel",
        display_name="Connecticut Followup Telephone Note",
        filename="CONNECTICUT FOLLOWUP TELEPHONE NOTE.docx",
        title="FOLLOWUP TELEPHONE NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "pmh", "psh", "medications", "allergies",
            "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_doctor_id="DC-22380",
    ),
    "connecticut_followup": TemplateSpec(
        template_id="connecticut_followup",
        display_name="Connecticut Followup Note",
        filename="CONNECTICUT FOLLOWUP NOTE.docx",
        title="FOLLOWUP NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "pmh", "psh", "medications", "allergies",
            "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_doctor_id="DC-22380",
    ),
    "carolina_new_patient": TemplateSpec(
        template_id="carolina_new_patient",
        display_name="Carolina New Patient Evaluation",
        filename="CAROLINA NEW PATIENT EVALUATION.docx",
        title="NEW PATIENT EVALUATION",
        kind="clinical_note",
        sections=[
            "chief_complaint", "hpi", "social_history", "ros", "pmh", "psh",
            "medications", "allergies", "physical_exam", "imaging",
            "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Assessment",
        ros_defaults=ROS_13_SYSTEM_DEFAULTS,
        default_pe=(
            "General:  The patient is a well-nourished and well-developed male/female who presents today "
            "for evaluation.  Vital Signs:  Stable.  Afebrile.  Height is _____ feet _____ inches and "
            "weight is _____ pounds.  HEENT:  Head is normocephalic.  Neck:  Supple.  Chest:  Nontender.  "
            "Cardiovascular:  Regular.  Abdomen:  Nontender.  Neurological:  Cranial nerves II through XII "
            "are grossly intact.  Musculoskeletal:  Reveals 5/5 strength throughout.  Deep tendon reflexes "
            "are 2/4 throughout.  Negative Hoffmann.  Negative clonus.  Negative Babinski sign.  "
            "Sensation is intact to pinprick and light touch throughout."
        ),
        default_doctor_id="DC-22380",
    ),
    "connecticut_surgical_cost": TemplateSpec(
        template_id="connecticut_surgical_cost",
        display_name="Surgical Cost Letter",
        filename="CONNECTICUT SURGICAL COST LETTER.docx",
        title="SURGICAL COST LETTER",
        kind="cost_letter",
        sections=["salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line"],
        assessment_heading="Conditions",
        default_doctor_id="DC-22089",
    ),
    "columna_followup": TemplateSpec(
        template_id="columna_followup",
        display_name="Columna Followup Note (Roush)",
        filename="Followup Note template - Columna.docx",
        title="FOLLOWUP NOTE",
        kind="clinical_note",
        sections=[
            "subjective", "ros", "medications", "allergies",
            "physical_exam", "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Impression",
        ros_defaults=ROS_COLUMNA_FOLLOWUP_DEFAULTS,
        default_doctor_id="DC-22089",
    ),
    "columna_new_patient": TemplateSpec(
        template_id="columna_new_patient",
        display_name="Columna New Patient Evaluation (Roush)",
        filename="New Patient Evaluation Template - Columna.docx",
        title="PATIENT EVALUATION",
        kind="clinical_note",
        sections=[
            "chief_complaint", "hpi", "family_history", "social_history", "ros",
            "pmh", "psh", "allergies", "medications", "physical_exam",
            "imaging", "diagnostic_assessment", "treatment_plan",
        ],
        assessment_heading="Diagnostic Impression",
        ros_defaults=_ORDERED_COLUMNA_NP_ROS,
        default_doctor_id="DC-22089",
    ),
}


def list_templates(templates_dir: Path = TEMPLATES_DIR) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for spec in TEMPLATES.values():
        out.append({
            "template_id": spec.template_id,
            "display_name": spec.display_name,
            "title": spec.title,
            "kind": spec.kind,
            "available": spec.path(templates_dir).is_file(),
            "sections": spec.sections,
            "ros_subsystems": list(spec.ros_defaults.keys()),
        })
    return out


def get_template(template_id: str) -> TemplateSpec:
    if template_id not in TEMPLATES:
        raise KeyError(f"Unknown template_id '{template_id}'. Available: {list(TEMPLATES)}")
    return TEMPLATES[template_id]


def get_doctor_signature(doctor_id: str, template_id: Optional[str] = None) -> DoctorSignature:
    did = (doctor_id or "").strip().upper()
    if did in DOCTOR_SIGNATURES:
        return DOCTOR_SIGNATURES[did]
    if template_id and template_id in TEMPLATES:
        return DOCTOR_SIGNATURES.get(TEMPLATES[template_id].default_doctor_id, DOCTOR_SIGNATURES["DC-22089"])
    return DOCTOR_SIGNATURES["DC-22089"]
