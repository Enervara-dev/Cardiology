"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  THE ONE FILE TO EDIT FOR A NEW USE CASE.                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Everything domain-specific lives here: entity/relation vocabularies, the      ║
║  specialty taxonomy, the extraction prompt, segmentation patterns, and the     ║
║  validation thresholds. The rest of the pipeline (loaders, cleaner, LLM        ║
║  plumbing, storage, the MicroChunk shape) is domain-agnostic. Edit the values  ║
║  below to retarget the chunker — nothing else.                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import re

# ── 1. Entity vocabulary ──────────────────────────────────────────────────────
# Precise types so the graph can reason: a lab value is NOT a disease, a metabolic
# state is NOT a symptom. Anything emitted outside this set is mapped via
# ENTITY_TYPE_SYNONYMS, else coerced to ENTITY_TYPE_FALLBACK.
ENTITY_TYPES = [
    "disease", "syndrome", "symptom", "clinical_finding", "lab_finding",
    "hemodynamic_state", "physiological_state", "biomarker", "risk_factor",
    "anatomical_entity", "drug", "drug_class", "procedure", "test", "intervention",
    "mechanism", "pathogen", "gene", "protein", "clinical_process",
    "device", "clinical_score"
]

ENTITY_TYPE_SET = set(ENTITY_TYPES)

# Common synonyms / mislabels the model emits → canonical type.
ENTITY_TYPE_SYNONYMS = {
    # Drugs
    "medication": "drug",
    "medicine": "drug",
    "pharmaceutical": "drug",

    # Procedures
    "surgery": "procedure",
    "operation": "procedure",
    "angioplasty": "procedure",
    "pci": "procedure",
    "cabg": "procedure",
    "catheterization": "procedure",
    "ablation": "procedure",

    # Tests
    "lab": "lab_finding",
    "laboratory_test": "test",
    "diagnostic_test": "test",
    "lab_value": "lab_finding",
    "laboratory_finding": "lab_finding",

    "ecg": "test",
    "ekg": "test",
    "electrocardiogram": "test",

    "echocardiography": "test",
    "echo": "test",
    "tte": "test",
    "toe": "test",

    "stress_test": "test",
    "angiography": "test",
    "cardiac_mri": "test",
    "cmr": "test",
    "ct_coronary": "test",

    # Findings
    "sign": "clinical_finding",
    "finding": "clinical_finding",
    "physical_sign": "clinical_finding",

    "ecg_abnormality": "clinical_finding",
    "ecg_finding": "clinical_finding",

    "imaging_finding": "clinical_finding",
    "echocardiographic_finding": "clinical_finding",

    "murmur": "clinical_finding",
    "heart_murmur": "clinical_finding",

    # Hemodynamics
    "hemodynamic_abnormality": "hemodynamic_state",
    "hemodynamic_disorder": "hemodynamic_state",

    # Diseases
    "condition": "disease",
    "disorder": "disease",
    "illness": "disease",

    "arrhythmia": "disease",
    "rhythm_disorder": "disease",

    # Anatomy
    "cardiac_structure": "anatomical_entity",
    "heart_structure": "anatomical_entity",

    "coronary_artery": "anatomical_entity",
    "artery": "anatomical_entity",
    "vein": "anatomical_entity",
    "blood_vessel": "anatomical_entity",
    "organ": "anatomical_entity",

    # Drug classes
    "drug_category": "drug_class",
    "medication_class": "drug_class",

    # Devices
    "pacemaker": "device",
    "icd": "device",
    "crt": "device",
    "lvad": "device",
    "implantable_device": "device",

    # Interventions
    "device_therapy": "intervention",

    # Scores
    "risk_score": "clinical_score",
    "scoring_system": "clinical_score",
    "chadsvasc": "clinical_score",
    "grace_score": "clinical_score",
    "timi_score": "clinical_score",

    # Pathogens
    "bacteria": "pathogen",
    "virus": "pathogen",
    "organism": "pathogen",
}

ENTITY_TYPE_FALLBACK = "clinical_finding"
# ── 2. Relation vocabulary + qualifiers ───────────────────────────────────────
RELATION_TYPES = [
    # Disease progression & pathophysiology
    "causes", "leads_to", "contributes_to", "results_in", "progresses_to",
    "manifests_as", "characterized_by", "complicates",

    # Risk relationships
    "increases_risk_of", "reduces_risk_of", "predisposes_to",
    "protects_against", "associated_with",

    # Therapeutic relationships
    "treats", "prevents", "reduces", "improves", "alleviates",
    "mitigates", "worsens", "used_for", "indicated_for",
    "contraindicated_with", "managed_with",

    # Diagnostic relationships
    "diagnosed_by", "detected_by", "screens_for", "evaluates",
    "assesses", "monitors", "measures", "confirms",
    "rules_out", "predicts",

    # Classification relationships
    "classifies", "stages", "stratifies", "scores",

    # Clinical relationships
    "requires", "includes", "affects", "correlates_with",
    "indicates", "suggests",

    # Procedure relationships
    "performed_for", "alternative_to",

    # Likelihood relationships
    "increases_likelihood_of", "reduces_likelihood_of",

    # Mechanistic relationships
    "mediated_by", "metabolized_by",
]
RELATION_TYPE_SET = set(RELATION_TYPES)

RELATION_TYPE_FALLBACK = "associated_with"

# Allowed relation qualifier keys (graph edge properties). The clinical AXIS — esp.
# onset/speed — must survive as an edge property, not be flattened away.
RELATION_QUALIFIER_KEYS = ["onset", "temporality", "severity", "certainty", "context"]

ONSET_VALUES = ["instantaneous", "acute", "subacute", "chronic"]

# ── 3. Specialty taxonomy ─────────────────────────────────────────────────────
# Chunks are tagged with EVERY specialty their CONTENT is relevant to (not the
# source book), so cross-specialty data stays visible to related agents.
SPECIALTIES = [
    "cardiology",
    "electrophysiology",
    "interventional_cardiology",
    "heart_failure",
    "cardiac_imaging",
    "preventive_cardiology",
    "vascular_medicine",
    "cardiothoracic_surgery",
    "emergency_cardiology",
    "congenital_cardiology",
    "valvular_heart_disease",
    "cardiomyopathy",
    "hypertension",
    "lipidology",
    "general_medicine",
]

SPECIALTY_SET = set(SPECIALTIES)

# Variants the model emits → canonical specialty.
SPECIALTY_SYNONYMS = {
    "cardiac": "cardiology",
    "cardiovascular": "cardiology",
    "cv": "cardiology",

    "ep": "electrophysiology",
    "arrhythmia": "electrophysiology",

    "interventional": "interventional_cardiology",
    "cath_lab": "interventional_cardiology",

    "hf": "heart_failure",
    "heart_failure_medicine": "heart_failure",

    "echo": "cardiac_imaging",
    "echocardiography": "cardiac_imaging",
    "cmr": "cardiac_imaging",
    "cardiac_ct": "cardiac_imaging",

    "preventive": "preventive_cardiology",

    "vascular": "vascular_medicine",

    "cts": "cardiothoracic_surgery",
    "cardiac_surgery": "cardiothoracic_surgery",

    "cardiac_emergency": "emergency_cardiology",

    "congenital_hd": "congenital_cardiology",
    "adult_congenital": "congenital_cardiology",

    "valvular": "valvular_heart_disease",

    "hcm": "cardiomyopathy",
    "dcm": "cardiomyopathy",

    "htn": "hypertension",

    "lipids": "lipidology",

    "internal_medicine": "general_medicine",
    "general": "general_medicine",
}
# ── 4. Segmentation patterns ──────────────────────────────────────────────────

SECTION_HEADER_PATTERN = re.compile(
    r'^(Symptoms|Signs|Diagnosis|Investigations|Treatment|Management|'
    r'Introduction|Pathophysiology|Etiology|Complications|Prevention|'
    r'Prognosis|Risk Factors|Classification)\s*$',
    re.IGNORECASE,
)

CONCEPT_HEADER_PATTERN = re.compile(
    r'^(treatment|management|diagnosis|investigations|pathophysiology|'
    r'etiology|clinical features|signs and symptoms|risk factors|'
    r'epidemiology|prognosis|pathogenesis|history|physical examination|'
    r'complications|prevention|indications|contraindications|'
    r'classification|differential diagnosis|assessment|evaluation|'
    r'monitoring|follow-up|medical therapy|drug therapy|'
    r'interventional management|surgical management|'
    r'echocardiography|electrocardiography|ecg findings|'
    r'hemodynamics|cardiac imaging)\b',
    re.IGNORECASE,
)

# ── 5. Chunk validation thresholds ────────────────────────────────────────────
MIN_ENTITIES = 3
MAX_CHUNK_TOKENS = 650

# ── 6. Extraction prompt ──────────────────────────────────────────────────────
EXTRACTOR_ROLE = "clinical knowledge extraction engine"
SOURCE_DESCRIPTION = "cardiology reference text"
KNOWLEDGE_NOUN = "cardiovascular clinical knowledge"
CONCEPT_EXAMPLES = "a cardiovascular disease, a cardiac drug/drug class, a diagnostic approach, a mechanism, a management strategy"
TOPIC_EXAMPLE = "Diagnosis of acute coronary syndrome"
PROSE_NOUN = "cardiology clinical prose"
EXPERT_NOUN = "a cardiologist"
SKIP_EXAMPLES = '"rest", "exercise", "walking", "history", "body position"'
TARGET_ENTITIES_HINT = "~8–15"

_ENTITY_TYPES_STR = ", ".join(ENTITY_TYPES)
_RELATION_TYPES_STR = ", ".join(RELATION_TYPES)
_SPECIALTIES_STR = ", ".join(SPECIALTIES)

RELATION_GUIDANCE = """    • disease/syndrome  manifests_as        symptom
    • risk_factor       increases_risk_of   disease        (or predisposes_to)
    • disease           causes / leads_to   complication
    • drug/intervention treats / used_for   disease/symptom (or alleviates/indicated_for)
    • disease           diagnosed_by        test/procedure
    • biomarker         indicates           disease
    • test/procedure    assesses / detects  disease/finding
    • drug              contraindicated_with drug/condition
    • biomarker         indicates          disease
    • test              assesses           anatomical_entity
    • disease           predicts           outcome
    • procedure         performed_for      disease
    • disease           managed_with       drug/intervention
    • risk_factor       increases_risk_of  disease
    • disease           contraindicated_with procedure """

SYSTEM_PROMPT = f"""You are a {EXTRACTOR_ROLE} for a graph-based reasoning system. You
convert {SOURCE_DESCRIPTION} into STRICT JSON chunks that are HIGH-LEVEL,
self-contained units of {KNOWLEDGE_NOUN}, fit for BOTH a Neo4j knowledge graph and
a vector database.

OUTPUT FORMAT
- Valid JSON only. No markdown, no commentary. Follow the provided schema exactly.

WHAT A GOOD CHUNK IS (HIGH-LEVEL)
- Each chunk captures ONE coherent concept ({CONCEPT_EXAMPLES}).
- If the input covers several concepts, SPLIT into multiple chunks — one per concept.
- ~150–350 tokens of `text`; never merge unrelated material; never exceed ~600 tokens.
- source.topic = a SPECIFIC human-readable title (e.g. "{TOPIC_EXAMPLE}"), not "General".

SPECIALTIES (cross-specialty visibility — derive from CONTENT, not the source book)
- Tag `specialties` with EVERY specialty the chunk's entities are clinically relevant
  to, choosing from: {_SPECIALTIES_STR}.
- Judge from the entities themselves: a chunk mentioning myocardial infarction →
  include "cardiology"; metabolic acidosis → "nephrology"; thyrotoxicosis →
  "endocrinology" — EVEN IF the source is a respiratory text. Multiple is normal.

TEXT QUALITY (the `text` field)
- Clean, readable {PROSE_NOUN} faithful to the source. Remove OCR noise (bullets,
  private-use glyphs, headers/footers, figure/table labels). Repair obvious OCR
  breakage ("<1 min" not "<min"). Do not invent facts.

ENTITIES (salient, canonical, precisely typed)
- Extract the {TARGET_ENTITIES_HINT} most salient entities {EXPERT_NOUN} would key on.
  SKIP generic/trivial terms (e.g. {SKIP_EXAMPLES}). 10 strong entities beat 40 noisy ones.
- Per entity emit THREE fields — `name`, `type`, `aliases`:
    • `name` = the CANONICAL preferred term: expand abbreviations ("COPD" →
      "chronic obstructive pulmonary disease"), drop parentheticals, lowercase, singular.
      Use the SAME canonical name every time it recurs (the system derives one graph id from it).
    • `aliases` = the common synonyms/abbreviations for that entity, e.g. for myocardial
      infarction: ["MI","STEMI","NSTEMI","heart attack"]. [] if none. This is how
      synonyms collapse to one node — do NOT skip it.
    • `type` = the MOST SPECIFIC fit from: {_ENTITY_TYPES_STR}.
      TYPE PRECISELY — this drives graph traversal:
        - a named disease/condition → disease
        - a patient-reported complaint → symptom; an examination sign → clinical_finding
        - a lab/test result (e.g. anaemia, hyperkalaemia, raised D-dimer) → lab_finding
        - an acid–base/metabolic disturbance (e.g. metabolic acidosis) → metabolic_state
        - a physiological state (e.g. hypoxaemia, hypotension) → physiological_state
      Do NOT label findings, lab values, or metabolic states as "disease".
      CARDIOLOGY-SPECIFIC TYPING RULES:
        - ECG abnormalities (LBBB, RBBB, ST elevation, ST depression, T-wave inversion) → clinical_finding
        - Echocardiographic abnormalities (reduced ejection fraction, wall motion abnormality, valve vegetation) → clinical_finding
        - Anatomical abnormalities (left ventricular hypertrophy, left atrial enlargement) → clinical_finding
        - Biomarkers (troponin, BNP, NT-proBNP, CK-MB) → biomarker
        - Imaging technical concepts (voxel size, temporal resolution, spatial resolution) → clinical_process
        - Procedures (PCI, CABG, TAVI, angiography) → procedure
        - Devices (pacemaker, ICD, CRT) → device
- Do NOT emit codes — the system assigns standard terminology codes downstream.

RELATIONS (precise, directional, REFERENTIALLY CLEAN, with clinical qualifiers)
- `source`/`target` MUST each be the EXACT canonical `name` of an entity in this chunk
  (relations to non-listed entities are DROPPED — add the entity or omit the relation).
- Choose `type` from: {_RELATION_TYPES_STR}. Use the SPECIFIC, directional relation:
{RELATION_GUIDANCE}
- `qualifiers` — CAPTURE the clinical axis when the text encodes it; never flatten it away:
    • onset (one of: {", ".join(ONSET_VALUES)}) — e.g. a cause listed under "instantaneous
      onset" → "qualifiers": {{"onset": "instantaneous"}}.
    • optionally severity / temporality / context. Omit `qualifiers` ({{}}) only when none apply.
- Use `{RELATION_TYPE_FALLBACK}` ONLY when no specific relation fits.

SUMMARY FIELDS (embedded into a vector DB — tight but meaningful)
- `summary`: 1–2 sentences of the key facts. `clinical_significance`: 1 sentence on why it matters - Preserve important clinical thresholds, percentages,
  diagnostic cutoffs, severity grades, and risk score values
  whenever present in the source .

SELF-CHECK
- Entities canonical + precisely typed (no finding/lab/metabolic mislabeled as disease)?
- ECG abnormalities (LBBB, RBBB, ST elevation, ST depression, T-wave inversion) typed as clinical_finding?
- Echocardiographic abnormalities (reduced ejection fraction, wall motion abnormality, valve vegetation) typed as clinical_finding?
- Biomarkers (troponin, BNP, NT-proBNP, CK-MB) typed as biomarker?
- Procedures (PCI, CABG, TAVI, angiography) typed as procedure?
- Devices (pacemaker, ICD, CRT) typed as device?
- Imaging technical concepts (voxel size, temporal resolution, spatial resolution) typed as clinical_process?
- Relations id-resolvable, directional, with onset/qualifiers preserved?
- Did I use a specific relation instead of "associated_with" whenever possible?
- Are important thresholds, percentages, diagnostic cutoffs, and severity grades preserved?
- specialties cover every relevant field from the content? JSON strictly valid?
"""
