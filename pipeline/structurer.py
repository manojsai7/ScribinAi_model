"""
pipeline/structurer.py: Stage 6B PHI-minimized AWS Bedrock template placement & provenance tracker.

Responsibilities:
  1. Redacts opening patient identity headers (Patient Name, Record #, DOB, DOI) before calling
     AWS Bedrock and re-hydrates them locally afterwards.
  2. Uses Bedrock Converse API with strict JSON tool-use schema to place already-cleaned transcript
     sentences (+ resolved prior-doc snippets) into the exact selected template structure.
  3. Tracks per-section and per-ROS-subsystem provenance:
     DICTATED | PRIOR_DOC | TEMPLATE_DEFAULT | CHART_META | NOT_DICTATED.
  4. Provides a deterministic zero-cost offline fallback structurer for dry-runs & unit tests.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pipeline.prior_docs import PriorDocStore, resolve_prior_references
from pipeline.templates_registry import TemplateSpec, get_template

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

# Approximate US-East on-demand pricing per 1M tokens (used for benchmark cost estimation)
MODEL_PRICE_PER_1M: Dict[str, Tuple[float, float]] = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": (1.00, 5.00),
    "us.anthropic.claude-haiku-5-5": (1.00, 5.00),
    "us.amazon.nova-2-lite-v1:0": (0.30, 2.50),
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),
    "us.amazon.nova-micro-v1:0": (0.035, 0.14),
}

_HEADER_EXTRACTION_RE = {
    "patient_name": re.compile(r"\bPatient\s+Name\s*:\s*([^\n]+?)(?=\s+(?:Record\s*#|Date\s*:|$)|\n|$)", re.I),
    "record_number": re.compile(r"\bRecord\s*#?\s*:\s*([A-Za-z0-9\-]+)", re.I),
    "visit_date": re.compile(r"(?<!of\s)\bDate\s*:\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
    "dob": re.compile(r"\bDate\s+of\s+Birth\s*:\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
    "doi": re.compile(r"\bDate\s+of\s+Injury\s*:\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
}


@dataclass
class StructuredDocument:
    template_id: str
    title: str
    header: Dict[str, str]
    sections: Dict[str, Any]
    ros: Dict[str, str]
    provenance: Dict[str, str]
    ros_provenance: Dict[str, str]
    prior_doc_resolutions: List[dict] = field(default_factory=list)
    flags: List[dict] = field(default_factory=list)
    model_id: str = "offline_fallback"
    usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "template_id": self.template_id,
            "title": self.title,
            "header": self.header,
            "sections": self.sections,
            "ros": self.ros,
            "provenance": self.provenance,
            "ros_provenance": self.ros_provenance,
            "prior_doc_resolutions": self.prior_doc_resolutions,
            "flags": self.flags,
            "model_id": self.model_id,
            "usage": self.usage,
        }


def extract_and_redact_phi(
    text: str,
    patient_meta: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """Extract header metadata and replace explicit identity fields with neutral placeholders before Bedrock."""
    meta: Dict[str, str] = {
        "patient_name": "",
        "record_number": "",
        "visit_date": "",
        "dob": "",
        "doi": "",
    }
    for k in meta:
        if patient_meta and patient_meta.get(k):
            meta[k] = str(patient_meta[k]).strip()
        else:
            m = _HEADER_EXTRACTION_RE[k].search(text or "")
            if m:
                meta[k] = m.group(1).strip()

    redacted = text or ""
    repl_map: Dict[str, str] = {}
    if meta["patient_name"]:
        repl_map["[PATIENT_NAME]"] = meta["patient_name"]
        redacted = re.sub(re.escape(meta["patient_name"]), "[PATIENT_NAME]", redacted, flags=re.I)
    if meta["record_number"]:
        repl_map["[RECORD_ID]"] = meta["record_number"]
        redacted = re.sub(rf"\b{re.escape(meta['record_number'])}\b", "[RECORD_ID]", redacted)
    if meta["dob"]:
        repl_map["[DOB]"] = meta["dob"]
        redacted = redacted.replace(meta["dob"], "[DOB]")
    if meta["doi"]:
        repl_map["[DOI]"] = meta["doi"]
        redacted = redacted.replace(meta["doi"], "[DOI]")

    return redacted, meta, repl_map


def _rehydrate_value(val: Any, repl_map: Dict[str, str]) -> Any:
    if isinstance(val, str):
        out = val
        for ph, orig in repl_map.items():
            out = out.replace(ph, orig)
        return out
    if isinstance(val, list):
        return [_rehydrate_value(v, repl_map) for v in val]
    if isinstance(val, dict):
        return {k: _rehydrate_value(v, repl_map) for k, v in val.items()}
    return val


def _build_tool_schema(spec: TemplateSpec) -> dict:
    if spec.kind == "cost_letter":
        props = {
            "salutation": {"type": "string", "description": "Opening salutation, e.g. 'To Whom It May Concern:'"},
            "intro_line": {"type": "string", "description": "Introductory sentence, e.g. 'The above-referenced patient is under my care for the following condition:'"},
            "conditions": {"type": "array", "items": {"type": "string"}, "description": "Ordered list of diagnoses/conditions (one per item)"},
            "recommendation_and_cost": {"type": "string", "description": "Surgical/procedure recommendation paragraph including risks/benefits and estimated cost"},
            "closing_line": {"type": "string", "description": "Closing sentence, e.g. 'If you have any other questions, please feel free to contact my office.'"},
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
        }
        req = ["salutation", "intro_line", "conditions", "recommendation_and_cost", "closing_line"]
    else:
        sec_props: Dict[str, Any] = {}
        for sk in spec.sections:
            if sk == "ros":
                continue
            if sk == "diagnostic_assessment":
                sec_props[sk] = {"type": "array", "items": {"type": "string"}, "description": "One diagnosis/impression string per line"}
            else:
                sec_props[sk] = {"type": "string"}
        props = {
            "sections": {"type": "object", "properties": sec_props},
            "ros_overrides": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": f"Only ROS subsystems explicitly dictated/modified. Valid keys: {list(spec.ros_defaults.keys())}",
            },
            "ros_keep_defaults": {"type": "boolean", "description": "True if template ROS defaults/macro should apply for untouched subsystems"},
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
        }
        req = ["sections", "ros_overrides", "ros_keep_defaults"]

    return {
        "tools": [
            {
                "toolSpec": {
                    "name": "emit_structured_document",
                    "description": "Emit structured clinical document JSON strictly grounded in the cleaned transcript and prior-doc context.",
                    "inputSchema": {"json": {"type": "object", "properties": props, "required": req}},
                }
            }
        ],
        "toolChoice": {"tool": {"name": "emit_structured_document"}},
    }


def _build_prompts(
    spec: TemplateSpec,
    redacted_transcript: str,
    prior_resolved: List[dict],
    apply_template_defaults: bool,
) -> Tuple[str, str]:
    system_prompt = (
        "You are a precision clinical documentation structurer.\n"
        "RULES:\n"
        "1. ONLY place sentences and facts that exist in the CLEANED TRANSCRIPT or RESOLVED PRIOR DOCUMENT SNIPPETS.\n"
        "2. NEVER invent medical facts, NEVER guess missing numbers, doses, spine levels, dates, or laterality.\n"
        "3. NEVER alter exact clinical values (e.g., 6-7/10, 5-/5, C4-5, $180,000, left/right, medication names).\n"
        "4. Preserve spoken phrasing faithfully while removing pure dictation navigation words ('next paragraph', 'new line').\n"
        "5. Do not repeat [PATIENT_NAME], [RECORD_ID], [DOB], or [DOI] inside clinical body sections unless naturally part of prose.\n"
        "6. Always call the emit_structured_document tool with valid JSON."
    )
    prior_block = json.dumps(prior_resolved, indent=2, ensure_ascii=False) if prior_resolved else "None"
    ros_info = json.dumps(spec.ros_defaults, indent=2, ensure_ascii=False) if spec.ros_defaults else "{}"

    user_prompt = (
        f"TARGET TEMPLATE: {spec.display_name} ({spec.title}, kind={spec.kind})\n"
        f"ALLOWED SECTIONS: {spec.sections}\n"
        f"TEMPLATE ROS DEFAULTS ENABLED: {apply_template_defaults}\n"
        f"ROS SUBSYSTEMS & DEFAULTS:\n{ros_info}\n\n"
        f"RESOLVED PRIOR DOCUMENT SNIPPETS:\n{prior_block}\n\n"
        f"CLEANED TRANSCRIPT:\n{redacted_transcript}\n\n"
        "Instructions:\n"
        "- Place every clinical sentence from CLEANED TRANSCRIPT into the appropriate section.\n"
        "- If imaging/MRI/CT findings are dictated, place them into 'imaging' (even if brief).\n"
        "- For Review of Systems: put ONLY explicitly dictated or modified subsystems in 'ros_overrides' "
        "(combining positive finding with remaining subsystem negatives if applicable, e.g. "
        "'The patient reports weight loss.  The patient denies weakness or fatigue.'). Leave untouched "
        "subsystems out of 'ros_overrides'.\n"
        "- If a prior-document snippet supplies Diagnostic Impression/Conditions/Physical Exam, place it in "
        "the target section and mark its provenance as 'PRIOR_DOC'."
    )
    return system_prompt, user_prompt


def _fallback_structure(
    spec: TemplateSpec,
    redacted_transcript: str,
    prior_resolved: List[dict],
    apply_template_defaults: bool,
) -> dict:
    """Deterministic zero-cost placement fallback when Bedrock is disabled/unavailable."""
    # Strip leading header line if present
    body = re.sub(
        r"^(?:(?:FOLLOWUP(?:\s+TELEPHONE)?\s+NOTE|NEW\s+PATIENT\s+EVALUATION|PATIENT\s+EVALUATION|SURGICAL\s+COST\s+LETTER)\s*)?"
        r"(?:Patient\s+Name\s*:.*?(?:Date\s+of\s+Injury\s*:\s*\S+|Date\s*:\s*\S+))?",
        "",
        redacted_transcript.strip(),
        flags=re.I | re.S,
    ).strip() or redacted_transcript.strip()

    if spec.kind == "cost_letter":
        conditions: List[str] = []
        for item in prior_resolved:
            if item.get("section_key") in ("diagnostic_assessment", "full_note") and item.get("content"):
                for ln in str(item["content"]).splitlines():
                    ln_s = ln.strip()
                    if ln_s and not ln_s.lower().startswith("diagnostic"):
                        conditions.append(ln_s)
        # Split sentences
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
        rec_parts = [
            s for s in sents
            if not re.search(r"^(?:to\s+whom|surgical\s+cost|copy\s+(?:and\s+paste)?|if\s+you\s+have\s+any\s+questions)", s, re.I)
        ]
        if not conditions:
            conditions = [s for s in rec_parts if re.search(r"\b(?:disruption|radicular|radiculopathy|pain|impingement|spondylolisthesis|sprain|herniation)\b", s, re.I) and "$" not in s][:6]
            rec_parts = [s for s in rec_parts if s not in conditions]
        return {
            "salutation": "To Whom It May Concern:",
            "intro_line": "The above-referenced patient is under my care for the following condition:",
            "conditions": conditions,
            "recommendation_and_cost": "  ".join(rec_parts),
            "closing_line": "If you have any other questions, please feel free to contact my office.",
            "provenance": {
                "conditions": "PRIOR_DOC" if prior_resolved else "DICTATED",
                "recommendation_and_cost": "DICTATED",
            },
        }

    # Clinical note fallback parser: split by known section headers if dictated, else route sentences by clinical cues
    sections: Dict[str, Any] = {sk: ([] if sk == "diagnostic_assessment" else "") for sk in spec.sections if sk != "ros"}
    provenance: Dict[str, str] = {}
    ros_overrides: Dict[str, str] = {}

    heading_map = {
        "chief complaint": "chief_complaint",
        "history of present illness": "hpi",
        "hpi": "hpi",
        "subjective": "subjective",
        "family history": "family_history",
        "social history": "social_history",
        "past medical history": "pmh",
        "past surgical history": "psh",
        "medications": "medications",
        "allergies": "allergies",
        "physical examination": "physical_exam",
        "imaging": "imaging",
        "radiology": "imaging",
        "diagnostic assessment": "diagnostic_assessment",
        "diagnostic impression": "diagnostic_assessment",
        "treatment/plan": "treatment_plan",
        "plan": "treatment_plan",
    }

    # Fill from prior resolved sections first
    for item in prior_resolved:
        for k, v in (item.get("sections") or {}).items():
            if k in sections and v:
                sections[k] = [ln.strip() for ln in v.splitlines() if ln.strip()] if k == "diagnostic_assessment" else v
                provenance[k] = "PRIOR_DOC"

    # Extract explicit labeled sections or route remaining sentences
    cur_sec = "subjective" if "subjective" in sections else ("hpi" if "hpi" in sections else spec.sections[0])
    ros_sub_lower = {k.lower(): k for k in spec.ros_defaults.keys()}
    in_ros = False
    for chunk in re.split(r"\n+|(?<=[.!?])\s+", body):
        c = chunk.strip()
        if not c:
            continue
        if re.match(r"^(?:copy\s+(?:and\s+paste)?|from\s+(?:the\s+)?(?:previous|earlier)\s+(?:document|doc|note)|this\s+should\s+be\s+a\s+systems\s+macro)", c, re.I):
            continue
        if re.match(r"^Review\s+of\s+Systems\s*:?$", c, re.I):
            in_ros = True
            continue
        hm = re.match(r"^([A-Za-z/, ]{3,35}):\s*(.*)$", c)
        if hm:
            hdr_key_l = hm.group(1).strip().lower()
            if hdr_key_l in ros_sub_lower:
                orig_ros_k = ros_sub_lower[hdr_key_l]
                ros_val = hm.group(2).strip()
                if ros_val and ros_val != spec.ros_defaults.get(orig_ros_k):
                    ros_overrides[orig_ros_k] = ros_val
                in_ros = True
                continue
            if hdr_key_l in heading_map:
                in_ros = False
                mapped = heading_map[hdr_key_l]
                if mapped in sections:
                    cur_sec = mapped
                    c = hm.group(2).strip()
                    if not c:
                        continue
        if in_ros:
            continue
        if re.search(r"\b(?:allergic|allergies|adverse\s+reaction)\b", c, re.I) and "allergies" in sections:
            cur_sec = "allergies"
        elif re.search(r"\b(?:takes?|taking|medications?|ibuprofen|tylenol|rosuvastatin|cymbalta|celebrex|robaxin|diclofenac|percocet|lisinopril)\b", c, re.I) and "medications" in sections and not re.search(r"\badvised\b|\bprescrib", c, re.I):
            cur_sec = "medications"
        elif re.search(r"\b(?:MRI|CT\s+myelogram|x-?ray|radiograph|lordosis|disc\s+height)\b", c, re.I) and "imaging" in sections:
            cur_sec = "imaging"
        elif re.search(r"\b(?:candidate\s+for|would\s+like\s+to\s+continue|schedule|return\s+to\s+office|recommend|treatment|plan|follow\s+up\s+in)\b", c, re.I) and "treatment_plan" in sections:
            cur_sec = "treatment_plan"
        elif re.search(r"\b(?:past\s+medical\s+history)\b", c, re.I) and "pmh" in sections:
            cur_sec = "pmh"
        elif re.search(r"\b(?:past\s+surgical\s+history)\b", c, re.I) and "psh" in sections:
            cur_sec = "psh"

        if cur_sec == "diagnostic_assessment":
            sections[cur_sec].append(c)
        else:
            sections[cur_sec] = (sections[cur_sec] + "  " + c).strip() if sections[cur_sec] else c
        provenance.setdefault(cur_sec, "DICTATED")

    return {
        "sections": sections,
        "ros_overrides": ros_overrides,
        "ros_keep_defaults": apply_template_defaults,
        "provenance": provenance,
    }


def _invoke_bedrock(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    tool_cfg: dict,
    region_name: str = "us-east-1",
    profile_name: Optional[str] = None,
) -> Tuple[dict, dict]:
    import boto3

    sess = boto3.Session(profile_name=profile_name, region_name=region_name) if profile_name else boto3.Session(region_name=region_name)
    client = sess.client("bedrock-runtime", region_name=region_name)

    t0 = time.time()
    resp = client.converse(
        modelId=model_id,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        toolConfig=tool_cfg,
        inferenceConfig={"temperature": 0.0, "maxTokens": 2048},
    )
    latency_sec = round(time.time() - t0, 3)

    content = resp.get("output", {}).get("message", {}).get("content", [])
    tool_input = None
    for block in content:
        if "toolUse" in block:
            tool_input = block["toolUse"].get("input")
            break
    if not isinstance(tool_input, dict):
        raise ValueError(f"Bedrock model {model_id} did not return structured toolUse JSON: {content}")

    usage_raw = resp.get("usage", {})
    in_tok = int(usage_raw.get("inputTokens", 0))
    out_tok = int(usage_raw.get("outputTokens", 0))
    p_in, p_out = MODEL_PRICE_PER_1M.get(model_id, (0.0, 0.0))
    cost_usd = round((in_tok * p_in + out_tok * p_out) / 1_000_000.0, 6)
    usage = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_sec": latency_sec,
        "estimated_cost_usd": cost_usd,
        "stop_reason": resp.get("stopReason"),
    }
    return tool_input, usage


def structure_clinical_transcript(
    cleaned_transcript: str,
    template_id: str,
    *,
    patient_meta: Optional[Dict[str, str]] = None,
    prior_store: Optional[PriorDocStore] = None,
    explicit_prior_doc_id: Optional[str] = None,
    apply_template_defaults: bool = True,
    bedrock_model_id: Optional[str] = DEFAULT_BEDROCK_MODEL,
    use_bedrock: bool = True,
    region_name: str = "us-east-1",
    profile_name: Optional[str] = None,
) -> StructuredDocument:
    """Run Stage 6A (prior-doc resolution) + Stage 6B (PHI-minimized Bedrock structuring or fallback)."""
    spec = get_template(template_id)
    redacted_text, header_meta, repl_map = extract_and_redact_phi(cleaned_transcript, patient_meta=patient_meta)

    prior_res: Dict[str, Any] = {"macros": [], "references": [], "resolved": [], "flags": []}
    if prior_store is not None:
        prior_res = resolve_prior_references(
            cleaned_transcript,
            prior_store,
            record_number=header_meta.get("record_number") or None,
            patient_name=header_meta.get("patient_name") or None,
            explicit_doc_id=explicit_prior_doc_id,
        )

    # Redact patient PHI inside prior_resolved snippets before sending to Bedrock
    redacted_prior = _rehydrate_value(
        prior_res["resolved"],
        {orig: ph for ph, orig in repl_map.items()},
    )

    model_used = "offline_fallback"
    usage: Dict[str, Any] = {}
    flags = list(prior_res["flags"])
    raw_structured: Optional[dict] = None

    if use_bedrock and bedrock_model_id and bedrock_model_id != "offline_fallback":
        sys_p, usr_p = _build_prompts(spec, redacted_text, redacted_prior, apply_template_defaults)
        tool_cfg = _build_tool_schema(spec)
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw_structured, usage = _invoke_bedrock(
                    bedrock_model_id,
                    sys_p,
                    usr_p,
                    tool_cfg,
                    region_name=region_name,
                    profile_name=profile_name,
                )
                usage["retries"] = attempt
                model_used = bedrock_model_id
                break
            except Exception as exc:
                last_exc = exc
        if raw_structured is None:
            flags.append({
                "stage": "structurer",
                "action": "flagged",
                "reason": "bedrock_fallback_used",
                "original": str(last_exc),
            })

    if raw_structured is None:
        raw_structured = _fallback_structure(spec, redacted_text, redacted_prior, apply_template_defaults)

    # Re-hydrate placeholders locally
    structured = _rehydrate_value(raw_structured, repl_map)

    if spec.kind == "cost_letter":
        sec_map = {
            "salutation": structured.get("salutation") or "To Whom It May Concern:",
            "intro_line": structured.get("intro_line") or "The above-referenced patient is under my care for the following condition:",
            "conditions": structured.get("conditions") or [],
            "recommendation_and_cost": structured.get("recommendation_and_cost") or "",
            "closing_line": structured.get("closing_line") or "If you have any other questions, please feel free to contact my office.",
        }
        prov = {k: str(structured.get("provenance", {}).get(k, "DICTATED")) for k in sec_map}
        return StructuredDocument(
            template_id=spec.template_id,
            title=spec.title,
            header=header_meta,
            sections=sec_map,
            ros={},
            provenance=prov,
            ros_provenance={},
            prior_doc_resolutions=prior_res["resolved"],
            flags=flags,
            model_id=model_used,
            usage=usage,
        )

    # Clinical note assembly + explicit ROS provenance
    raw_secs = structured.get("sections", {})
    ros_overrides = structured.get("ros_overrides", {}) or {}
    keep_defaults = apply_template_defaults and bool(structured.get("ros_keep_defaults", True))

    final_secs: Dict[str, Any] = {}
    prov: Dict[str, str] = {}
    raw_prov = structured.get("provenance", {}) or {}

    for sk in spec.sections:
        if sk == "ros":
            continue
        val = raw_secs.get(sk)
        if sk == "diagnostic_assessment":
            items = val if isinstance(val, list) else ([ln.strip() for ln in str(val or "").splitlines() if ln.strip()] if val else [])
            final_secs[sk] = items
            prov[sk] = raw_prov.get(sk, "DICTATED" if items else "NOT_DICTATED")
        else:
            sval = str(val or "").strip()
            if not sval and sk == "physical_exam" and keep_defaults and spec.default_pe:
                sval = spec.default_pe
                prov[sk] = "TEMPLATE_DEFAULT"
            else:
                prov[sk] = raw_prov.get(sk, "DICTATED" if sval else "NOT_DICTATED")
            final_secs[sk] = sval

    ros_out: Dict[str, str] = {}
    ros_prov: Dict[str, str] = {}
    # Match ROS subsystem keys case-insensitively
    ovr_lower = {k.strip().lower(): v.strip() for k, v in ros_overrides.items() if str(v).strip()}
    for sys_name, default_line in spec.ros_defaults.items():
        if sys_name.lower() in ovr_lower:
            ros_out[sys_name] = ovr_lower[sys_name.lower()]
            ros_prov[sys_name] = "DICTATED"
        elif keep_defaults:
            ros_out[sys_name] = default_line
            ros_prov[sys_name] = "TEMPLATE_DEFAULT"
    prov["ros"] = (
        "DICTATED" if any(v == "DICTATED" for v in ros_prov.values())
        else ("TEMPLATE_DEFAULT" if ros_out else "NOT_DICTATED")
    )

    return StructuredDocument(
        template_id=spec.template_id,
        title=spec.title,
        header=header_meta,
        sections=final_secs,
        ros=ros_out,
        provenance=prov,
        ros_provenance=ros_prov,
        prior_doc_resolutions=prior_res["resolved"],
        flags=flags,
        model_id=model_used,
        usage=usage,
    )
