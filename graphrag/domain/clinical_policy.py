"""
graphrag.domain.clinical_policy
─────────────────────────────────
Structured clinical decision policy for the triage + answer layers — the
guideline-aligned rules that shape ranking, urgency, questioning, escalation,
and patient-facing tone.

⭐ EDIT FOR A NEW SPECIALTY/USE CASE. This is where triage behaviour is tuned:
which symptoms carry the most weight, which red flags force escalation, how many
clarifying questions are allowed, and the prose policies woven into the answer
prompt. The code (pipeline + answer_prompt) reads from here; nothing clinical is
hardcoded in the logic.
"""

from __future__ import annotations

import re

# ── Follow-up questioning budget ──────────────────────────────────────────────
# The triage layer may ask up to this many clarifying questions in one turn when
# severity or ambiguity warrants it (was effectively 1 before).
MAX_FOLLOWUP_QUESTIONS: int = 3

# ── Diagnostic loop termination ───────────────────────────────────────────────
# Terminal state for the diagnostic process. The session already carries a turn
# counter (SessionMemory.turn_count / WorkingMemory.turn_count); once the user
# has taken more than MAX_DIAGNOSTIC_TURNS turns — OR the gatekeeper stops needing
# follow-ups — the pipeline forces the intent to ASSESSMENT_READY so Stage 4
# concludes with a final assessment instead of looping on more questions.
MAX_DIAGNOSTIC_TURNS: int = 2
ASSESSMENT_READY_INTENT: str = "assessment_ready"

# Appended to the answer system prompt (Stage 4) when the diagnostic process is
# terminal — exact wording per the loop-prevention contract.
ASSESSMENT_READY_INSTRUCTION: str = (
    "CRITICAL INSTRUCTION: You have collected enough symptoms. Do NOT ask any "
    "further follow-up questions. Provide your final assessment and recommendations "
    "strictly based on the provided context."
)

# Appended when routing falls to NO_RETRIEVAL during a medical interaction — the
# model must wrap up from memory instead of defaulting to open-ended chat.
NO_RETRIEVAL_CONCLUDE_INSTRUCTION: str = (
    "CRITICAL INSTRUCTION: No new clinical information is being retrieved. "
    "Summarize the findings already gathered in this conversation, give your best "
    "assessment and clear next-step recommendations, and conclude — do NOT ask "
    "further follow-up questions or prolong the interaction."
)


def closure_directive(
    *,
    intent: str,
    needs_followup: bool,
    memory_only: bool,
    has_findings: bool,
) -> str | None:
    """
    Resolve the terminal/closure constraint to append at Stage 4, or None.

    - NO_RETRIEVAL during a medical interaction → conclude from memory.
    - assessment_ready (or the gatekeeper needing no more follow-ups) → final
      assessment, no further questions.
    Gated on `has_findings` so greetings / non-clinical turns are never forced
    to "conclude".
    """
    if not has_findings:
        return None
    if memory_only:
        return NO_RETRIEVAL_CONCLUDE_INSTRUCTION
    if intent == ASSESSMENT_READY_INTENT or not needs_followup:
        return ASSESSMENT_READY_INSTRUCTION
    return None

# ── High-signal symptoms (drive ranking + urgency) ────────────────────────────
# Prose, for prompt injection. Mirrors the canonical risk keys in the memory
# layer (session_memory/domain/risk_rules.py) but is phrased for the LLM.
HIGH_SIGNAL_SYMPTOMS_TEXT = (
     "chest pain, exertional chest discomfort, palpitations, syncope, presyncope, "
    "severe shortness of breath, orthopnoea, paroxysmal nocturnal dyspnoea, "
    "leg swelling, hypotension, severe hypertension, signs of shock, elevated "
    "cardiac biomarkers, and significant ECG abnormalities"
)

# ── Emergency red flags (respiratory / cardiopulmonary) ───────────────────────
# Prose list for the gatekeeper emergency section.
RED_FLAGS_TEXT = (
    "persistent or crushing chest pain; chest pain radiating to the arm, jaw, "
    "neck, shoulder, or back; fainting or loss of consciousness (syncope); "
    "severe palpitations with dizziness or collapse; severe shortness of breath "
    "at rest; signs of cardiogenic shock; symptoms suggestive of acute heart "
    "failure; symptoms suggestive of aortic dissection; or severe hypotension "
    "or hypertensive emergency"

)

# Deterministic backstop — STRONG, present-tense red-flag phrases. The pipeline
# escalates to the emergency message when any of these match the user's message,
# even if the LLM gatekeeper missed it. Patterns are intentionally conservative
# (they require explicit severity) so ordinary complaints like "can't breathe
# properly" or a past "chest pain last week" do NOT trip them.
RED_FLAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "crushing_chest_pain": re.compile(
        r"\b(crushing|severe|persistent|constant|tight|heavy)\b.{0,20}\bchest\s+pain\b"
        r"|\bchest\s+pain\b.{0,30}\b(won'?t|doesn'?t|wont)\s+(go\s+away|stop|ease)\b"
        r"|\bcrushing\b.{0,15}\bchest\b",
        re.IGNORECASE,
    ),

    "radiating_chest_pain": re.compile(
        r"\bchest\s+pain\b.{0,40}\b(arm|jaw|neck|shoulder|back)\b"
        r"|\bpain\b.{0,30}\bradiat\w*\b.{0,20}\b(arm|jaw|neck|shoulder|back)\b",
        re.IGNORECASE,
    ),

    "syncope": re.compile(
        r"\b(faint(ed|ing)?|passed\s+out|black(ed)?\s+out|collapse(d|ing)?|lost\s+consciousness)\b",
        re.IGNORECASE,
    ),

    "severe_palpitations": re.compile(
        r"\b(severe|sudden|rapid)\s+palpitation(s)?\b"
        r"|\bheart\s+(racing|pounding)\b.{0,20}\b(dizzy|faint|collapse)\b",
        re.IGNORECASE,
    ),

    "cardiogenic_shock": re.compile(
        r"\bshock\b"
        r"|\bcold\s+clammy\s+skin\b"
        r"|\bvery\s+low\s+blood\s+pressure\b"
        r"|\bsevere\s+hypotension\b",
        re.IGNORECASE,
    ),

    "acute_heart_failure": re.compile(
        r"\bsevere\s+short(ness)?\s+of\s+breath\b"
        r"|\bbreathless\s+at\s+rest\b"
        r"|\borthopn(o|oe)a\b"
        r"|\bparoxysmal\s+nocturnal\s+dyspn(o|oe)a\b",
        re.IGNORECASE,
    ),

    "aortic_dissection": re.compile(
        r"\b(tearing|ripping)\b.{0,20}\b(chest|back)\s+pain\b"
        r"|\bsudden\s+severe\s+chest\s+pain\b.{0,30}\bback\b",
        re.IGNORECASE,
    ),

    "hypertensive_emergency": re.compile(
        r"\bblood\s+pressure\b.{0,15}\b(220|230|240)\b"
        r"|\bhypertensive\s+emergency\b",
        re.IGNORECASE,
    ),

    "haemoptysis": re.compile(
        r"\bcough(ing)?\s+up\s+blood\b|\bhaemoptysis\b",
        re.IGNORECASE,
    ),
}

def detect_red_flags(text: str) -> list[str]:
    """Return the names of any emergency red flags present in `text`."""
    if not text:
        return []
    return [name for name, pat in RED_FLAG_PATTERNS.items() if pat.search(text)]


# ── Answer-layer policy blocks (woven into the answer system prompt) ───────────

DIFFERENTIAL_POLICY = f"""PATIENT-FRIENDLY DIFFERENTIAL POLICY
- Offer the 1 to 3 most likely cardiovascular explanations for the symptoms. Discuss them in order of likelihood.
- Explain each possibility in simple terms (e.g., explain "heart failure" as "the heart muscle not pumping blood as strongly as it should").
- Weight high-signal features heavily: {HIGH_SIGNAL_SYMPTOMS_TEXT}, but frame them gently (e.g., "chest pain" or "racing heart").
- Do NOT present a dry, bulleted list of potential diagnoses. Instead, weave them into a natural explanation of what might be happening.
- Talk about serious "can't-miss" causes only if their warning signs are actually present, explaining in simple words what findings would point toward or away from them."""

UNCERTAINTY_POLICY = """HANDLING UNCERTAINTY WITH EMPATHY
- If we need more clues but the situation seems low risk: explain that heart symptoms can have many simple causes, reassure the patient, suggest simple comfort measures, and ask one or two gentle questions to help clarify.
- If the symptoms could point to a serious issue: be direct but calm. Avoid false reassurance, explain why a timely medical check is the safest next step, and highlight the specific signs that mean they should get care right away."""

QUESTIONING_POLICY = f"""CONVERSATIONAL TRIAGE QUESTIONS
- Ask follow-up questions only when necessary to understand the situation. Frame them conversationally, like a doctor asking during a chat.
- Ask about symptoms in everyday language (e.g., ask if the chest discomfort happens when walking or climbing stairs, rather than asking for "exertional relationship").
- Limit follow-ups to at most {MAX_FOLLOWUP_QUESTIONS} questions, focusing only on the most important ones.
- If you already have enough clues to give safe guidance, do not ask any more questions."""

SAFEGUARDS = """GENERATION SAFEGUARDS
- No FALSE REASSURANCE: never imply something is harmless when red flags or high-signal \
features are present.
- No PANIC: stay calm and measured; avoid alarming language for low-risk situations.
- No DIAGNOSTIC DUMPING: don't overwhelm with exhaustive lists, jargon, or encyclopedic \
detail. Keep it concise and readable.
- ALWAYS end with clear, concrete next steps (self-care, what to monitor, and exactly \
when/where to seek care)."""
