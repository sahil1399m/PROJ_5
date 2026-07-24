"""
translator.py — English ↔ Marathi translation using Gemini Flash.
Handles bilingual support for HTE department queries and answers.
"""

from __future__ import annotations
import re


# ── Translation Functions ─────────────────────────────────────────────────────

def translate_to_marathi(text: str, gemini_client) -> str:
    """
    Translate English text to Marathi using Gemini Flash.
    Keeps technical terms, numbers, proper nouns in English.
    """
    if not text or not text.strip():
        return ""

    prompt = f"""Translate the following text from English to Marathi.

Rules:
- Keep technical terms in English (AICTE, MSBTE, NAAC, DTE, etc.)
- Keep numbers, percentages, dates in their original form
- Keep proper nouns (college names, city names) in English
- Keep document names and scheme names in English
- Translate naturally — not word-for-word
- Use formal Marathi (शिष्टाचार भाषा)

Text to translate:
{text}

Marathi translation:"""

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        print(f"[Translator] English→Marathi failed: {e}")
        return ""


def translate_to_english(text: str, gemini_client) -> str:
    """
    Translate Marathi query to English for better retrieval.
    """
    if not text or not text.strip():
        return text

    # Quick check — if mostly ASCII, probably already English
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / len(text)
    if ascii_ratio > 0.8:
        return text

    prompt = f"""Translate the following Marathi text to English.
Keep technical terms and proper nouns as-is.

Marathi text: {text}

English translation:"""

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        print(f"[Translator] Marathi→English failed: {e}")
        return text


def detect_language(text: str) -> str:
    """
    Detect if text is primarily English or Marathi.
    Returns 'english' or 'marathi'.
    """
    # Devanagari Unicode range: \u0900-\u097F
    devanagari_count = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    if devanagari_count > len(text) * 0.2:
        return "marathi"
    return "english"


def translate_query_if_needed(query: str, gemini_client) -> tuple[str, str]:
    """
    Detect language of query.
    If Marathi, translate to English for retrieval.
    Returns (english_query, detected_language).
    """
    lang = detect_language(query)
    if lang == "marathi":
        english_query = translate_to_english(query, gemini_client)
        return english_query, "marathi"
    return query, "english"