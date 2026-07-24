"""
intent_classifier.py — 14-intent classifier for HTE department queries
Uses Groq Llama 3.3 70B for fast, accurate intent classification.
"""

from __future__ import annotations
import json
import re


# ── Intent Definitions ────────────────────────────────────────────────────────

INTENT_MAP = {
    "ADMISSION": {
        "label":       "Admission Policy",
        "icon":        "📝",
        "color":       "#60a5fa",
        "description": "Questions about admission procedures, cutoffs, CAP rounds",
        "keywords":    ["admission", "cutoff", "merit", "cap round", "application", "seat", "entrance"],
    },
    "FEE_STRUCTURE": {
        "label":       "Fee Structure",
        "icon":        "💰",
        "color":       "#34d399",
        "description": "Fee regulation, tuition fees, scholarship deductions",
        "keywords":    ["fee", "fees", "tuition", "payment", "charges", "fee regulation"],
    },
    "EXAM_POLICY": {
        "label":       "Exam Policy",
        "icon":        "📋",
        "color":       "#fbbf24",
        "description": "MSBTE/university exams, results, revaluation",
        "keywords":    ["exam", "examination", "result", "revaluation", "msbte", "university exam", "backlog"],
    },
    "FACULTY_RULES": {
        "label":       "Faculty Rules",
        "icon":        "👨‍🏫",
        "color":       "#a78bfa",
        "description": "Faculty recruitment, qualifications, service rules",
        "keywords":    ["faculty", "teacher", "professor", "lecturer", "recruitment", "qualification", "aicte norms"],
    },
    "AFFILIATION": {
        "label":       "Affiliation",
        "icon":        "🏛️",
        "color":       "#f87171",
        "description": "College affiliation, approval, recognition process",
        "keywords":    ["affiliation", "approval", "recognition", "new college", "new course", "aicte approval"],
    },
    "SCHOLARSHIP": {
        "label":       "Scholarship",
        "icon":        "🎓",
        "color":       "#34d399",
        "description": "Scholarship schemes, eligibility, application",
        "keywords":    ["scholarship", "stipend", "freeship", "ebc", "obc scholarship", "minority", "sc st scholarship"],
    },
    "INFRASTRUCTURE": {
        "label":       "Infrastructure",
        "icon":        "🏗️",
        "color":       "#60a5fa",
        "description": "Infrastructure requirements for colleges",
        "keywords":    ["infrastructure", "building", "lab", "library", "land", "facilities", "hostel building"],
    },
    "HOSTEL": {
        "label":       "Hostel",
        "icon":        "🏠",
        "color":       "#fbbf24",
        "description": "Hostel facilities, rules, fees",
        "keywords":    ["hostel", "accommodation", "mess", "warden", "residential"],
    },
    "RESEARCH_POLICY": {
        "label":       "Research Policy",
        "icon":        "🔬",
        "color":       "#a78bfa",
        "description": "PhD, research grants, innovation policy",
        "keywords":    ["research", "phd", "grant", "innovation", "startup", "incubation", "publication"],
    },
    "GRIEVANCE": {
        "label":       "Grievance",
        "icon":        "📣",
        "color":       "#f87171",
        "description": "Student/faculty grievances, complaints, redressal",
        "keywords":    ["grievance", "complaint", "redressal", "appeal", "dispute", "ombudsman"],
    },
    "ACCREDITATION": {
        "label":       "Accreditation",
        "icon":        "🏆",
        "color":       "#34d399",
        "description": "NAAC, NBA, NIRF rankings, accreditation process",
        "keywords":    ["naac", "nba", "nirf", "accreditation", "ranking", "grade", "assessment"],
    },
    "PLACEMENT": {
        "label":       "Placement",
        "icon":        "💼",
        "color":       "#60a5fa",
        "description": "Placement rules, TPO, industry collaboration",
        "keywords":    ["placement", "job", "campus", "tpo", "training", "internship", "industry"],
    },
    "DOCUMENT_REQUEST": {
        "label":       "Document Request",
        "icon":        "📄",
        "color":       "#fbbf24",
        "description": "Certificates, transcripts, attestation",
        "keywords":    ["certificate", "transcript", "document", "attestation", "verification", "migration"],
    },
    "GENERAL_INFO": {
        "label":       "General Info",
        "icon":        "ℹ️",
        "color":       "#94a3b8",
        "description": "General HTE department information",
        "keywords":    [],
    },
}


# ── Classifier ────────────────────────────────────────────────────────────────

def classify_intent(query: str, groq_client) -> dict:
    """
    Classify user query into one of 14 HTE intents.
    First tries keyword matching, then LLM for complex queries.
    """
    query_lower = query.lower()

    # Fast keyword-based pre-classification
    for intent_key, info in INTENT_MAP.items():
        for kw in info["keywords"]:
            if kw in query_lower:
                return {
                    "intent":     intent_key,
                    "label":      info["label"],
                    "icon":       info["icon"],
                    "color":      info["color"],
                    "method":     "keyword",
                    "confidence": "high",
                    "reasoning":  f"Matched keyword: '{kw}'",
                }

    # LLM-based classification for complex queries
    intent_list = "\n".join(
        f"- {k}: {v['description']}" for k, v in INTENT_MAP.items()
    )
    prompt = f"""You are an intent classifier for a Maharashtra Higher & Technical Education (HTE) department Q&A system.

Classify this question into exactly ONE intent from the list below.

Question: "{query}"

Available intents:
{intent_list}

Respond ONLY with valid JSON:
{{"intent": "INTENT_KEY", "confidence": "high|medium|low", "reasoning": "brief reason"}}"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=150,
        )
        text   = response.choices[0].message.content.strip()
        text   = re.sub(r"```json|```", "", text).strip()
        result = json.loads(text)
        intent = result.get("intent", "GENERAL_INFO")

        if intent not in INTENT_MAP:
            intent = "GENERAL_INFO"

        info = INTENT_MAP[intent]
        return {
            "intent":     intent,
            "label":      info["label"],
            "icon":       info["icon"],
            "color":      info["color"],
            "method":     "llm",
            "confidence": result.get("confidence", "medium"),
            "reasoning":  result.get("reasoning", ""),
        }

    except Exception as e:
        print(f"[IntentClassifier] Failed: {e}")
        return {
            "intent":     "GENERAL_INFO",
            "label":      "General Info",
            "icon":       "ℹ️",
            "color":      "#94a3b8",
            "method":     "fallback",
            "confidence": "low",
            "reasoning":  "",
        }


def get_intent_info(intent_key: str) -> dict:
    """Get full info dict for an intent key."""
    return INTENT_MAP.get(intent_key, INTENT_MAP["GENERAL_INFO"])


def list_all_intents() -> list:
    """Return all intents as a list for UI display."""
    return [{"key": k, **v} for k, v in INTENT_MAP.items()]