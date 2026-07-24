"""
citation_builder.py — Build rich citation cards from ChromaDB metadata.
Extracts page numbers, document categories, and formats citations for UI.
"""

from __future__ import annotations
import re
import os


# ── Document Registry ─────────────────────────────────────────────────────────
# Maps filename patterns to human-readable document info

DOC_REGISTRY = {
    # Admission
    "admission":        {"full_name": "Admission Policy Document",          "authority": "DTE Maharashtra",          "type": "Policy"},
    "cap":              {"full_name": "CAP Round Guidelines",               "authority": "DTE Maharashtra",          "type": "Guideline"},
    "merit":            {"full_name": "Merit List Preparation Rules",       "authority": "DTE Maharashtra",          "type": "Rules"},
    # Fees
    "fee":              {"full_name": "Fee Regulation Document",            "authority": "Maharashtra Fee Regulator","type": "Regulation"},
    "tuition":          {"full_name": "Tuition Fee Circular",               "authority": "HTE Department",           "type": "Circular"},
    # Exams
    "msbte":            {"full_name": "MSBTE Examination Guidelines",       "authority": "MSBTE",                    "type": "Guideline"},
    "exam":             {"full_name": "Examination Policy",                 "authority": "University/MSBTE",         "type": "Policy"},
    # Faculty
    "faculty":          {"full_name": "Faculty Recruitment Rules",          "authority": "AICTE / UGC",              "type": "Rules"},
    "aicte":            {"full_name": "AICTE Approval Process Handbook",    "authority": "AICTE",                    "type": "Handbook"},
    # Affiliation
    "affiliation":      {"full_name": "Affiliation Manual",                 "authority": "University",               "type": "Manual"},
    "approval":         {"full_name": "Approval Process Document",          "authority": "AICTE / DTE",              "type": "Process"},
    # Scholarship
    "scholarship":      {"full_name": "Scholarship Scheme Document",        "authority": "Social Welfare Dept",      "type": "Scheme"},
    "freeship":         {"full_name": "Freeship Card Guidelines",           "authority": "HTE Department",           "type": "Guideline"},
    # Accreditation
    "naac":             {"full_name": "NAAC Accreditation Manual",          "authority": "NAAC",                     "type": "Manual"},
    "nba":              {"full_name": "NBA Accreditation Process",          "authority": "NBA",                      "type": "Process"},
    # Infrastructure
    "infrastructure":   {"full_name": "Infrastructure Norms Document",      "authority": "AICTE",                    "type": "Norms"},
    # General
    "gr":               {"full_name": "Government Resolution",              "authority": "Government of Maharashtra","type": "GR"},
    "circular":         {"full_name": "Official Circular",                  "authority": "HTE Department",           "type": "Circular"},
    "guideline":        {"full_name": "Official Guidelines",                "authority": "HTE Department",           "type": "Guideline"},
}

CATEGORY_COLORS = {
    "admission":    "#60a5fa",
    "fees":         "#34d399",
    "exams":        "#fbbf24",
    "faculty":      "#a78bfa",
    "affiliation":  "#f87171",
    "scholarships": "#34d399",
    "infrastructure":"#60a5fa",
    "hostel":       "#fbbf24",
    "accreditation":"#34d399",
    "placement":    "#60a5fa",
    "general":      "#94a3b8",
}


# ── Core Functions ────────────────────────────────────────────────────────────

def extract_page_numbers(chunk_text: str) -> list[int]:
    """Extract [PAGE N] markers from chunk text."""
    pages = re.findall(r"\[PAGE\s+(\d+)\]", chunk_text)
    return [int(p) for p in pages]


def get_doc_info(filename: str) -> dict:
    """Look up document info from registry based on filename."""
    filename_lower = filename.lower()
    for key, info in DOC_REGISTRY.items():
        if key in filename_lower:
            return info
    # Default
    name = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ").title()
    return {
        "full_name": name,
        "authority": "HTE Department",
        "type":      "Document",
    }


def build_citations(docs: list[str], metas: list[dict], scores: list[float] = None) -> list[dict]:
    """
    Build rich citation objects from retrieved chunks.

    Returns list of:
    {
        "filename":   str,
        "full_name":  str,
        "authority":  str,
        "type":       str,
        "category":   str,
        "pages":      [int],
        "relevance":  float,
        "excerpt":    str,
        "color":      str,
    }
    """
    citations = []
    seen_files = {}  # filename → citation index (for dedup + merging)

    for i, (doc, meta) in enumerate(zip(docs, metas)):
        filename = meta.get("source", "Unknown")
        category = meta.get("category", "general")
        score    = scores[i] if scores and i < len(scores) else 0.0

        # Extract pages from chunk
        pages = extract_page_numbers(doc)

        if filename in seen_files:
            # Merge pages into existing citation
            idx = seen_files[filename]
            for p in pages:
                if p not in citations[idx]["pages"]:
                    citations[idx]["pages"].append(p)
            # Keep highest relevance score
            citations[idx]["relevance"] = max(citations[idx]["relevance"], score)
            continue

        doc_info = get_doc_info(filename)
        color    = CATEGORY_COLORS.get(category, "#94a3b8")

        # Clean excerpt (remove page markers)
        excerpt = re.sub(r"\[PAGE\s+\d+\]", "", doc).strip()
        excerpt = " ".join(excerpt.split())[:200]  # 200 char preview

        citation = {
            "filename":  filename,
            "full_name": doc_info["full_name"],
            "authority": doc_info["authority"],
            "type":      doc_info["type"],
            "category":  category,
            "pages":     sorted(pages),
            "relevance": score,
            "excerpt":   excerpt,
            "color":     color,
        }
        seen_files[filename] = len(citations)
        citations.append(citation)

    # Sort by relevance
    citations.sort(key=lambda x: x["relevance"], reverse=True)
    return citations


def format_citation_for_llm(citations: list[dict]) -> str:
    """Format citations into a string for LLM context."""
    lines = []
    for c in citations:
        pages_str = f"Pages {', '.join(str(p) for p in c['pages'])}" if c["pages"] else "N/A"
        lines.append(
            f"• {c['full_name']} [{c['authority']}] — {pages_str} (relevance: {c['relevance']:.2f})"
        )
    return "\n".join(lines)


def render_citation_cards_html(citations: list[dict]) -> str:
    """Render citation cards as HTML for Streamlit."""
    if not citations:
        return '<div style="color:#475569;font-size:0.82rem">No document citations available.</div>'

    cards = []
    for c in citations:
        pages_str = (
            f"Pages {', '.join(str(p) for p in c['pages'][:5])}"
            if c["pages"] else "Page N/A"
        )
        relevance_pct = int(c["relevance"] * 100)
        rel_color     = "#34d399" if c["relevance"] > 0.6 else "#fbbf24" if c["relevance"] > 0.3 else "#f87171"

        cards.append(f"""
<div style="background:rgba(255,255,255,0.025);border:1px solid rgba(255,255,255,0.07);
     border-left:4px solid {c['color']};border-radius:0 12px 12px 0;
     padding:0.8rem 1rem;margin:0.5rem 0">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.3rem">
    <div>
      <span style="font-weight:700;color:#e2e8f0;font-size:0.88rem">📄 {c['full_name']}</span>
      <span style="background:rgba(255,255,255,0.05);color:#94a3b8;padding:1px 8px;
            border-radius:6px;font-size:0.65rem;font-weight:700;margin-left:0.5rem">{c['type']}</span>
    </div>
    <span style="color:{rel_color};font-size:0.72rem;font-weight:700;
          background:rgba(255,255,255,0.04);padding:2px 8px;border-radius:8px">{relevance_pct}% match</span>
  </div>
  <div style="font-size:0.75rem;color:#64748b;margin-bottom:0.3rem">
    🏛️ {c['authority']} &nbsp;·&nbsp; 📑 {pages_str} &nbsp;·&nbsp;
    <span style="color:{c['color']}">{c['category'].upper()}</span>
  </div>
  <div style="font-size:0.78rem;color:#475569;font-style:italic;line-height:1.5">
    "{c['excerpt']}..."
  </div>
</div>""")

    return "\n".join(cards)