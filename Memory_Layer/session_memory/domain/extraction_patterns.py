"""
session_memory.domain.extraction_patterns
───────────────────────────────────────────
Regex/keyword patterns the heuristic state extractor uses to pull medical
context out of a user message.

⭐ EDIT FOR A NEW SPECIALTY/USE CASE. The extractor logic
(`state_extractor.py`) is domain-agnostic — it iterates EXTRACTION_PATTERNS and
applies the demographic/name patterns below. To retarget, change the patterns
here; leave the code alone.

Each pattern dict maps a canonical term → list of regex alternatives. The first
alternative that matches (case-insensitive) records the canonical term.
"""

from __future__ import annotations

import re

# ── Clinical entity patterns ──────────────────────────────────────────────────

# ── Clinical entity patterns ──────────────────────────────────────────────────

SYMPTOM_PATTERNS: dict[str, list[str]] = {
    "chest_pain": [
        r"\bchest pain\b",
        r"\bchest tightness\b",
        r"\bchest pressure\b",
        r"\bchest heaviness\b",
        r"\btight chest\b",
    ],

    "shortness_of_breath": [
        r"\bshortness of breath\b",
        r"\bbreathing difficult\b",
        r"\bcan'?t breathe\b",
        r"\bbreathless(ness)?\b",
        r"\bout of breath\b",
        r"\bdyspn\w*\b",
    ],

    "cough": [
        r"\bcough(ing)?\b",
    ],

    "wheezing": [
        r"\bwheez(e|es|ing|y)\b",
    ],

    "haemoptysis": [
        r"\bcough(ing)?\s+up\s+blood\b",
        r"\bcoughing\s+blood\b",
        r"\bblood\s+in\s+(the\s+)?(sputum|phlegm|mucus)\b",
        r"\b(haemoptysis|hemoptysis)\b",
        r"\bspitting\s+blood\b",
    ],

    "palpitations": [
        r"\bpalpitations?\b",
        r"\bracing heart\b",
        r"\bheart racing\b",
        r"\bpounding heart\b",
        r"\bheart pounding\b",
        r"\bfluttering\b",
    ],

    "tachycardia": [
        r"\bfast heart rate\b",
        r"\brapid heartbeat\b",
        r"\btachycard\w*\b",
    ],

    "bradycardia": [
        r"\bslow heart rate\b",
        r"\bslow heartbeat\b",
        r"\bbradycard\w*\b",
    ],

    "syncope": [
        r"\bfaint(ed|ing)?\b",
        r"\bpassed out\b",
        r"\bblack(ed)? out\b",
        r"\bcollaps(e|ed)\b",
        r"\blost consciousness\b",
    ],

    "presyncope": [
        r"\bnear fainting\b",
        r"\balmost fainted\b",
        r"\bfelt faint\b",
        r"\blightheaded\b",
    ],

    "dizziness": [
        r"\bdizzy\b",
        r"\bdizziness\b",
        r"\blightheaded\b",
    ],

    "fatigue": [
        r"\bfatigue\b",
        r"\btired\b",
        r"\bexhausted\b",
    ],

    "exercise_intolerance": [
        r"\bexercise intolerance\b",
        r"\bunable to exercise\b",
        r"\bcan't exercise\b",
        r"\breduced exercise capacity\b",
    ],

    "orthopnea": [
        r"\borthopn\w*\b",
        r"\bshort of breath lying down\b",
        r"\bbreathless lying down\b",
        r"\bneed extra pillows\b",
    ],

    "paroxysmal_nocturnal_dyspnea": [
        r"\bparoxysmal nocturnal dyspnea\b",
        r"\bPND\b",
        r"\bwake up short of breath\b",
        r"\bwaking up gasping\b",
    ],

    "leg_swelling": [
        r"\bleg swelling\b",
        r"\bswollen legs\b",
        r"\bleg edema\b",
    ],

    "ankle_swelling": [
        r"\bankle swelling\b",
        r"\bswollen ankles\b",
        r"\bankle edema\b",
    ],

    "peripheral_edema": [
        r"\bperipheral edema\b",
        r"\bfluid retention\b",
        r"\bwater retention\b",
    ],

    "cyanosis": [
        r"\b(blue|bluish|grey|gray|purple) (lips?|fingers?|fingertips?|face|skin|nails?)\b",
        r"\blips? (are )?(turning )?(blue|bluish)\b",
    ],

    "diaphoresis": [
        r"\bdiaphoresis\b",
        r"\bprofuse sweating\b",
        r"\bcold sweat\b",
        r"\bclammy\b",
    ],

    "jaw_pain": [
        r"\bjaw pain\b",
        r"\bpain in jaw\b",
    ],

    "left_arm_pain": [
        r"\bleft arm pain\b",
        r"\bpain down left arm\b",
        r"\bradiating to left arm\b",
    ],

    "confusion": [
        r"\bconfus(ed|ion)\b",
        r"\bdisorient\w+\b",
    ],

    "severe_weakness": [
        r"\b(severe|extreme) weakness\b",
        r"\bvery weak\b",
        r"\bcan'?t stand\b",
    ],
}

# ── Trigger / pattern recognition ─────────────────────────────────────────────

TRIGGER_PATTERNS: dict[str, list[str]] = {
    "morning": [
        r"\bin the morning(s)?\b",
        r"\bmorning(s)?\b",
        r"\bwhen i wake\b",
    ],

    "exertion": [
        r"\b(exercise|exertion|physical activity)\b",
        r"\bwhen i (walk|run|climb)\b",
        r"\bclimbing stairs\b",
        r"\bwalking\b",
    ],

    "stress": [
        r"\bstress\b",
        r"\banxiety\b",
        r"\bemotional stress\b",
    ],

    "lying_flat": [
        r"\blying flat\b",
        r"\bwhen lying down\b",
        r"\bsupine\b",
    ],

    "night": [
        r"\bat night\b",
        r"\bnight ?time\b",
        r"\bduring sleep\b",
    ],

    "after_eating": [
        r"\bafter (eating|meals?|food)\b",
    ],

    "cold_exposure": [
        r"\bcold weather\b",
        r"\bcold exposure\b",
    ],
}

# ── Chronic conditions ────────────────────────────────────────────────────────

CHRONIC_PATTERNS: dict[str, list[str]] = {
    "hypertension": [
        r"\bhypertension\b",
        r"\bhigh blood pressure\b",
        r"\bhigh bp\b",
    ],

    "coronary_artery_disease": [
        r"\bcoronary artery disease\b",
        r"\bCAD\b",
        r"\bischemic heart disease\b",
    ],

    "heart_failure": [
        r"\bheart failure\b",
        r"\bcardiac failure\b",
        r"\bcongestive heart failure\b",
        r"\bCHF\b",
    ],

    "atrial_fibrillation": [
        r"\batrial fibrillation\b",
        r"\bAF\b",
        r"\bAFib\b",
    ],

    "cardiomyopathy": [
        r"\bcardiomyopathy\b",
    ],

    "valvular_heart_disease": [
        r"\bvalvular heart disease\b",
        r"\bheart valve disease\b",
    ],

    "diabetes": [
        r"\bdiabetes\b",
        r"\bdiabetic\b",
    ],

    "hyperlipidemia": [
        r"\bhyperlipidemia\b",
        r"\bhigh cholesterol\b",
        r"\bdyslipidemia\b",
    ],
}

# ── Cardiology conditions ─────────────────────────────────────────────────────

CONDITION_PATTERNS: dict[str, list[str]] = {
    "myocardial_infarction": [
        r"\bmyocardial infarction\b",
        r"\bheart attack\b",
        r"\bMI\b",
    ],

    "acute_coronary_syndrome": [
        r"\bacute coronary syndrome\b",
        r"\bACS\b",
    ],

    "unstable_angina": [
        r"\bunstable angina\b",
    ],

    "stable_angina": [
        r"\bstable angina\b",
    ],

    "arrhythmia": [
        r"\barrhythmia\b",
        r"\birregular heartbeat\b",
    ],

    "aortic_stenosis": [
        r"\baortic stenosis\b",
    ],

    "myocarditis": [
        r"\bmyocarditis\b",
    ],

    "pericarditis": [
        r"\bpericarditis\b",
    ],
}

# ── Allergies ─────────────────────────────────────────────────────────────────

ALLERGY_PATTERNS: dict[str, list[str]] = {
    "aspirin": [
        r"\baspirin allergy\b",
        r"\ballergic to aspirin\b",
    ],

    "penicillin": [
        r"\bpenicillin allergy\b",
        r"\ballergic to penicillin\b",
    ],

    "contrast_dye": [
        r"\bcontrast allergy\b",
        r"\biodinated contrast allergy\b",
    ],
}

# ── Cardiology medications ────────────────────────────────────────────────────

DRUG_PATTERNS: dict[str, list[str]] = {
    "aspirin": [r"\baspirin\b"],

    "clopidogrel": [r"\bclopidogrel\b", r"\bplavix\b"],

    "ticagrelor": [r"\bticagrelor\b", r"\bbrilinta\b"],

    "atorvastatin": [r"\batorvastatin\b", r"\blipitor\b"],

    "rosuvastatin": [r"\brosuvastatin\b", r"\bcrestor\b"],

    "metoprolol": [r"\bmetoprolol\b"],

    "bisoprolol": [r"\bbisoprolol\b"],

    "amlodipine": [r"\bamlodipine\b"],

    "lisinopril": [r"\blisinopril\b"],

    "ramipril": [r"\bramipril\b"],

    "losartan": [r"\blosartan\b"],

    "valsartan": [r"\bvalsartan\b"],

    "furosemide": [r"\bfurosemide\b", r"\blasix\b"],

    "spironolactone": [r"\bspironolactone\b"],

    "warfarin": [r"\bwarfarin\b"],

    "apixaban": [r"\bapixaban\b", r"\beliquis\b"],

    "rivaroxaban": [r"\brivaroxaban\b", r"\bxarelto\b"],
}

SEVERITY_PATTERNS: dict[str, list[str]] = {
    "mild":     [r"\bmild\b", r"\bslight\b"],
    "moderate": [r"\bmoderate\b", r"\bmedium\b"],
    "severe":   [r"\bsevere\b", r"\bextreme\b", r"\bintense\b", r"\bvery bad\b"],
}

# ── Demographics ──────────────────────────────────────────────────────────────

DURATION_RE = re.compile(
    r"(?:for|since|over|past|last)\s+"
    r"(\d+\s+(?:second|minute|hour|day|week|month|year)s?|yesterday|this morning)",
    re.IGNORECASE,
)

AGE_RE  = re.compile(r"\b(\d{1,3})\s*(?:year(?:s)?\s*old|y\.?o\.?)\b", re.IGNORECASE)
SEX_RE  = re.compile(r"\b(male|female|man|woman)\b", re.IGNORECASE)

SEX_NORMALISE = {"man": "male", "woman": "female"}

# ── Name extraction ───────────────────────────────────────────────────────────
# We pull a first name when the patient explicitly introduces themselves. The
# answer prompt uses it to address the user naturally instead of as "patient".
#
# High-confidence patterns first — these are explicit declarations and almost
# never produce false positives.
NAME_EXPLICIT_RES: list[re.Pattern[str]] = [
    re.compile(r"\bmy name is ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bthe name'?s ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bname'?s ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bcall me ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
    re.compile(r"\bthis is ([A-Z][a-zA-Z'\-]{1,30})(?:\s+speaking|\s+here|\s*[,.])"),
    re.compile(r"\bi go by ([A-Za-z][A-Za-z'\-]{1,30})\b", re.IGNORECASE),
]

# Lower-confidence: "I am X" / "I'm X". Only trust if X looks like a name —
# capitalised in the original text AND not a common adjective / state word.
NAME_SOFT_RE = re.compile(r"\b[Ii]\s*'?\s*[am]{1,2}\s+([A-Z][a-zA-Z'\-]{1,30})\b")

# Common words that can follow "I'm" / "I am" but are NOT names. Lowercased.
NAME_STOPWORDS: frozenset[str] = frozenset({
    # states / feelings
    "sick", "tired", "fine", "ok", "okay", "good", "bad", "well", "great",
    "happy", "sad", "worried", "scared", "confused", "anxious", "depressed",
    "stressed", "exhausted", "hungry", "thirsty", "dizzy", "nauseous", "dying",
    "fasting", "bleeding", "burning", "shaking", "freezing",
    # statuses
    "married", "single", "pregnant", "diabetic", "allergic", "asthmatic",
    "hypertensive", "vegetarian", "vegan", "lost", "ready", "back", "done",
    "late", "early", "here", "there", "home", "outside", "indoors",
    # progressive verbs after "I'm"
    "having", "feeling", "going", "trying", "looking", "doing", "taking",
    "thinking", "wondering", "asking", "calling", "writing", "experiencing",
    "suffering", "noticing", "starting", "ending", "drinking", "eating",
    # other common
    "afraid", "unsure", "unable", "old", "young", "new", "sorry", "sure",
    "really", "always", "never", "still", "just", "also", "very",
})
