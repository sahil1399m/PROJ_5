"""
crag.py — Corrective RAG pipeline for HTE Department Q&A System
Implements: Yan et al. 2024 (arXiv:2401.15884)

Pipeline:
  Query → Gemini rewrite → ChromaDB retrieve → CrossEncoder score
       → CORRECT/AMBIGUOUS/INCORRECT → IBM Granite answer + citations
"""

from __future__ import annotations
import os
import json
import time
import re
from dotenv import load_dotenv

load_dotenv()

# ── Thresholds ────────────────────────────────────────────────────────────────
UPPER_THRESHOLD = -2.5   # logit ≥ this → CORRECT  (PDF only)
LOWER_THRESHOLD = -6.0   # logit < this → INCORRECT (web only)
# Between → AMBIGUOUS (PDF + web)

# ── Tavily allowed domains ────────────────────────────────────────────────────
HTE_DOMAINS = [
    "maharashtra.gov.in",
    "dte.maharashtra.gov.in",
    "msbte.org.in",
    "aicte-india.org",
    "ugc.ac.in",
    "education.gov.in",
    "msde.gov.in",
    "startupindia.gov.in",
]


# ══════════════════════════════════════════════════════════════════════════════
# NODE 1 — QUERY REWRITING (Gemini Flash)
# ══════════════════════════════════════════════════════════════════════════════

def node_rewrite_query(raw_query: str, gemini_client) -> dict:
    """
    Rewrite user's natural language question into a structured search context
    and classify the intent for routing.
    """
    prompt = f"""You are an expert query analyzer for a Higher & Technical Education (HTE) 
department knowledge base system.

Analyze this question and return ONLY valid JSON:

Question: "{raw_query}"

Return:
{{
  "search_context": "optimized search query for semantic retrieval (keep key terms, remove filler words)",
  "intent": "one of: ADMISSION | FEE_STRUCTURE | EXAM_POLICY | FACULTY_RULES | AFFILIATION | SCHOLARSHIP | INFRASTRUCTURE | HOSTEL | RESEARCH_POLICY | GRIEVANCE | ACCREDITATION | PLACEMENT | GENERAL_INFO | DOCUMENT_REQUEST",
  "language": "english or marathi",
  "key_entities": ["entity1", "entity2"],
  "is_policy_question": true or false,
  "requires_latest_data": true or false
}}"""

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        text = response.text.strip()
        text = re.sub(r"```json|```", "", text).strip()
        return json.loads(text)
    except Exception as e:
        print(f"[CRAG] Query rewrite failed: {e}")
        return {
            "search_context":      raw_query,
            "intent":              "GENERAL_INFO",
            "language":            "english",
            "key_entities":        [],
            "is_policy_question":  True,
            "requires_latest_data": False,
        }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 2 — DENSE RETRIEVAL (ChromaDB + Gemini Embeddings)
# ══════════════════════════════════════════════════════════════════════════════

def node_retrieve(query: str, gemini_client, collection, n: int = 10) -> tuple[list, list]:
    """
    Embed query using Gemini embedding-001 and retrieve top-n chunks from ChromaDB.
    """
    for attempt in range(3):
        try:
            result    = gemini_client.models.embed_content(
                model="models/gemini-embedding-001",
                contents=query,
            )
            embedding = result.embeddings[0].values
            break
        except Exception as e:
            print(f"[CRAG] Embedding attempt {attempt+1} failed: {e}")
            time.sleep(3)
            embedding = None

    if embedding is None:
        return [], []

    results = collection.query(
        query_embeddings=[embedding],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )

    docs  = results["documents"][0]
    metas = results["metadatas"][0]
    return docs, metas


# ══════════════════════════════════════════════════════════════════════════════
# NODE 3 — RELEVANCE EVALUATION (CrossEncoder)
# ══════════════════════════════════════════════════════════════════════════════

def node_evaluate(query: str, docs: list, reranker) -> tuple[list, list, str]:
    """
    Score each retrieved chunk using CrossEncoder raw logits.
    Returns (norm_scores, raw_logits, confidence_label).
    """
    if not docs:
        return [], [], "INCORRECT"

    import numpy as np

    pairs      = [(query, doc) for doc in docs]
    raw_logits = reranker.predict(pairs)
    raw_logits = np.array(raw_logits)
    max_logit  = float(raw_logits.max())

    norm_scores = (1 / (1 + np.exp(-raw_logits))).tolist()

    print(f"[CRAG] Max logit: {max_logit:.3f} | Thresholds: CORRECT≥{UPPER_THRESHOLD}, INCORRECT<{LOWER_THRESHOLD}")

    if max_logit >= UPPER_THRESHOLD:
        confidence = "CORRECT"
    elif max_logit < LOWER_THRESHOLD:
        confidence = "INCORRECT"
    else:
        confidence = "AMBIGUOUS"

    return norm_scores, raw_logits.tolist(), confidence


# ══════════════════════════════════════════════════════════════════════════════
# NODE 4 — WEB SEARCH FALLBACK (Tavily)
# ══════════════════════════════════════════════════════════════════════════════

def node_web_search(query: str, tavily_client, intent: str) -> tuple[str, list]:
    """
    Search live web for HTE-related information.
    Returns (context_string, source_links).
    """
    # Build intent-aware search query
    intent_prefix = {
        "ADMISSION":       "Maharashtra admission policy",
        "FEE_STRUCTURE":   "Maharashtra fee regulation",
        "EXAM_POLICY":     "MSBTE exam policy",
        "FACULTY_RULES":   "AICTE faculty recruitment",
        "AFFILIATION":     "Maharashtra university affiliation",
        "SCHOLARSHIP":     "Maharashtra scholarship scheme",
        "ACCREDITATION":   "NAAC AICTE accreditation",
    }.get(intent, "Maharashtra HTE department")

    search_query = f"{intent_prefix} {query}"

    try:
        results = tavily_client.search(
            query=search_query,
            search_depth="advanced",
            max_results=5,
            include_domains=HTE_DOMAINS,
        )
        snippets = []
        sources  = []
        for r in results.get("results", []):
            content = r.get("content", "")[:600]
            title   = r.get("title", "")
            url     = r.get("url", "")
            if content:
                snippets.append(f"[{title}]\n{content}")
                sources.append({"name": title, "url": url})

        return "\n\n".join(snippets), sources

    except Exception as e:
        print(f"[CRAG] Web search failed: {e}")
        return "", []


# ══════════════════════════════════════════════════════════════════════════════
# NODE 5 — ANSWER SYNTHESIS (IBM Granite 4.0)
# ══════════════════════════════════════════════════════════════════════════════

def node_synthesize(
    query:          str,
    context:        str,
    metas:          list,
    confidence:     str,
    intent:         str,
    granite_client,
    groq_client,
    use_granite:    bool = True,
) -> dict:
    """
    Synthesize a grounded, cited answer using IBM Granite 4.0.
    Falls back to Groq Llama 3.3 for web-only responses.
    """
    # Build citation context
    citations = []
    if metas:
        seen = set()
        for meta in metas:
            src = meta.get("source", "")
            cat = meta.get("category", "")
            if src and src not in seen:
                citations.append(f"• {src} [{cat}]")
                seen.add(src)

    citation_block = "\n".join(citations) if citations else "Live web search"

    system_prompt = f"""You are an expert AI assistant for the Maharashtra Higher & Technical Education (HTE) Department.

Your role: Answer questions about HTE policies, admissions, fees, exams, faculty rules, scholarships, and affiliated colleges — using ONLY the provided context.

Rules:
1. Base your answer STRICTLY on the provided context
2. Always cite the source document(s) you used
3. If the context doesn't fully answer the question, say so clearly
4. Be precise — give specific numbers, dates, and policy names when available
5. Structure your answer clearly with sections if needed
6. Confidence level: {confidence} — reflect this in your answer tone

Intent: {intent}
Sources used: {citation_block}"""

    user_prompt = f"""Context from HTE documents:
{context}

Question: {query}

Provide a comprehensive, accurate answer with:
1. Direct answer to the question
2. Relevant policy details / rules / procedures
3. Source references
4. Any important caveats or conditions"""

    # Use IBM Granite for document-grounded answers
    if use_granite and confidence in ["CORRECT", "AMBIGUOUS"]:
        try:
            from ibm_watsonx_ai import APIClient, Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference

            credentials = Credentials(
                url=os.getenv("IBM_URL", "https://us-south.ml.cloud.ibm.com"),
                api_key=os.getenv("IBM_API_KEY"),
            )
            model = ModelInference(
                model_id="ibm/granite-4-8b-instruct",
                credentials=credentials,
                project_id=os.getenv("IBM_PROJECT_ID"),
                params={
                    "max_new_tokens": 1024,
                    "temperature":    0.1,
                    "repetition_penalty": 1.1,
                },
            )
            messages = [
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ]
            response = model.chat(messages=messages)
            answer   = response["choices"][0]["message"]["content"].strip()

            return {
                "answer":     answer,
                "model_used": "IBM Granite 4.0",
                "citations":  citations,
            }
        except Exception as e:
            print(f"[CRAG] Granite failed, falling back to Groq: {e}")

    # Groq Llama 3.3 fallback
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        answer = response.choices[0].message.content.strip()
        return {
            "answer":     answer,
            "model_used": "Groq Llama 3.3 70B",
            "citations":  citations,
        }
    except Exception as e:
        return {
            "answer":     f"Unable to generate answer: {e}",
            "model_used": "None",
            "citations":  [],
        }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 6 — MARATHI TRANSLATION (Gemini Flash)
# ══════════════════════════════════════════════════════════════════════════════

def node_translate_to_marathi(text: str, gemini_client) -> str:
    """Translate answer to Marathi using Gemini Flash."""
    try:
        prompt   = f"Translate the following text to Marathi. Keep technical terms, numbers, and proper nouns in English:\n\n{text}"
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        print(f"[CRAG] Marathi translation failed: {e}")
        return ""


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_crag(
    query:          str,
    gemini_client,
    collection,
    reranker,
    granite_client,
    groq_client,
    tavily_client,
    translate:      bool = False,
) -> dict:
    """
    Full CRAG pipeline orchestrator.

    Returns:
    {
        "answer":           str,
        "confidence":       "CORRECT" | "AMBIGUOUS" | "INCORRECT",
        "intent":           str,
        "model_used":       str,
        "citations":        [str],
        "source_links":     [{"name": str, "url": str}],
        "raw_logits":       [float],
        "norm_scores":      [float],
        "retrieved_docs":   [str],
        "doc_metas":        [dict],
        "search_context":   str,
        "marathi_answer":   str,
        "action":           str,
    }
    """
    result = {
        "answer":         "",
        "confidence":     "",
        "intent":         "",
        "model_used":     "",
        "citations":      [],
        "source_links":   [],
        "raw_logits":     [],
        "norm_scores":    [],
        "retrieved_docs": [],
        "doc_metas":      [],
        "search_context": query,
        "marathi_answer": "",
        "action":         "",
    }

    # ── Step 1: Query Rewriting ───────────────────────────────────────────────
    print(f"\n[CRAG] Step 1: Rewriting query...")
    rewrite = node_rewrite_query(query, gemini_client)
    search_context = rewrite.get("search_context", query)
    intent         = rewrite.get("intent", "GENERAL_INFO")
    result["intent"]         = intent
    result["search_context"] = search_context
    print(f"[CRAG] Intent: {intent} | Search: {search_context}")

    # ── Step 2: Dense Retrieval ───────────────────────────────────────────────
    print(f"[CRAG] Step 2: Retrieving from ChromaDB...")
    docs, metas = node_retrieve(search_context, gemini_client, collection, n=10)
    result["retrieved_docs"] = docs
    result["doc_metas"]      = metas
    print(f"[CRAG] Retrieved {len(docs)} chunks")

    # ── Step 3: Relevance Evaluation ─────────────────────────────────────────
    print(f"[CRAG] Step 3: Evaluating relevance...")
    norm_scores, raw_logits, confidence = node_evaluate(query, docs, reranker)
    result["confidence"]  = confidence
    result["norm_scores"] = norm_scores
    result["raw_logits"]  = raw_logits
    print(f"[CRAG] Confidence: {confidence}")

    # ── Step 4: Context Building (based on confidence) ────────────────────────
    print(f"[CRAG] Step 4: Building context ({confidence})...")
    context      = ""
    source_links = []

    if confidence == "CORRECT":
        # Top-5 most relevant chunks only
        result["action"] = "Using verified document knowledge (PDF only)"
        top_docs  = docs[:5]
        top_metas = metas[:5]
        context   = _build_doc_context(top_docs, top_metas)

    elif confidence == "AMBIGUOUS":
        # All retrieved chunks + web search
        result["action"] = "Using document knowledge + live web search"
        doc_context  = _build_doc_context(docs, metas)
        web_context, source_links = node_web_search(query, tavily_client, intent)
        context = f"=== DOCUMENT KNOWLEDGE ===\n{doc_context}\n\n=== LIVE WEB DATA ===\n{web_context}"

    else:  # INCORRECT
        # Web search only
        result["action"] = "Documents insufficient — using live web search"
        context, source_links = node_web_search(query, tavily_client, intent)
        metas = []  # no doc citations

    result["source_links"] = source_links

    # ── Step 5: Answer Synthesis ──────────────────────────────────────────────
    print(f"[CRAG] Step 5: Synthesizing answer with IBM Granite...")
    use_granite = confidence in ["CORRECT", "AMBIGUOUS"]
    synthesis   = node_synthesize(
        query=query,
        context=context,
        metas=metas,
        confidence=confidence,
        intent=intent,
        granite_client=granite_client,
        groq_client=groq_client,
        use_granite=use_granite,
    )
    result["answer"]     = synthesis["answer"]
    result["model_used"] = synthesis["model_used"]
    result["citations"]  = synthesis["citations"]

    # ── Step 6: Marathi Translation (optional) ────────────────────────────────
    if translate and result["answer"]:
        print(f"[CRAG] Step 6: Translating to Marathi...")
        result["marathi_answer"] = node_translate_to_marathi(
            result["answer"], gemini_client
        )

    print(f"[CRAG] ✅ Done | Model: {result['model_used']} | Confidence: {confidence}\n")
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_doc_context(docs: list, metas: list) -> str:
    """Format retrieved chunks into a readable context string."""
    parts = []
    for doc, meta in zip(docs, metas):
        src = meta.get("source", "Unknown")
        cat = meta.get("category", "")
        parts.append(f"[Source: {src} | Category: {cat}]\n{doc}")
    return "\n\n---\n\n".join(parts)