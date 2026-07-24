"""
data_ingestion.py — Ingest HTE department PDFs into ChromaDB
using Google gemini-embedding-001 with resume capability.
"""

import os
import glob
import time
import chromadb
import pdfplumber
from dotenv import load_dotenv
from google import genai

load_dotenv()

# ── Gemini Embedding Client ───────────────────────────────────────────────────
client_genai = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

COLLECTION_NAME = "hte_docs"
CHROMA_PATH     = "chroma_db"
CHUNK_SIZE      = 400   # smaller chunks = more precise retrieval
OVERLAP         = 60    # word overlap between chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """Get Gemini embedding-001 vector for a text chunk."""
    for attempt in range(3):
        try:
            result = client_genai.models.embed_content(
                model="models/gemini-embedding-001",
                contents=text,
            )
            return result.embeddings[0].values
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                print(f"\n⚠️  Rate limit hit — waiting 65 seconds...")
                time.sleep(65)
            else:
                print(f"  Embedding error (attempt {attempt+1}): {e}")
                time.sleep(3)
    return None


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str, chunk_size=CHUNK_SIZE, overlap=OVERLAP) -> list[dict]:
    """
    Split text into overlapping word chunks.
    Returns list of {text, chunk_index} dicts.
    """
    words  = text.split()
    chunks = []
    i      = 0
    idx    = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk_text  = " ".join(chunk_words)
        if len(chunk_text.strip()) >= 80:
            chunks.append({
                "text":        chunk_text,
                "chunk_index": idx,
                "source":      source,
                "word_start":  i,
                "word_end":    i + len(chunk_words),
            })
            idx += 1
        i += chunk_size - overlap
    return chunks


# ── PDF Text Extraction ───────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract full text from PDF using pdfplumber."""
    full_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    # Add page marker for citation purposes
                    full_text += f"\n[PAGE {page_num + 1}]\n{text}\n"
    except Exception as e:
        print(f"  PDF extraction error: {e}")
    return full_text


# ── Main Ingestion ────────────────────────────────────────────────────────────

def ingest_pdfs():
    """
    Ingest all PDFs from data/ folder into ChromaDB.
    Resumes from where it stopped — skips already-embedded files.
    """
    # ── Connect to ChromaDB ───────────────────────────────────────────────────
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        print(f"✅ Resuming — existing collection has {collection.count()} chunks")
    except Exception:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print("🆕 Created new ChromaDB collection: hte_docs")

    # ── Find already embedded sources ─────────────────────────────────────────
    existing     = collection.get(include=["metadatas"])
    already_done = set()
    for meta in existing["metadatas"]:
        already_done.add(meta.get("source", ""))

    print(f"📋 Already embedded: {len(already_done)} files")

    # ── Find all PDFs ─────────────────────────────────────────────────────────
    pdf_files = sorted(glob.glob("data/**/*.pdf", recursive=True))
    print(f"📁 Found {len(pdf_files)} PDFs total\n")

    doc_id    = collection.count()
    new_files = 0

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        category = os.path.basename(os.path.dirname(pdf_path))  # subfolder name

        if filename in already_done:
            print(f"⏭️  Skipping (done): {filename}")
            continue

        print(f"\n📄 Processing: {filename} [{category}]")
        new_files += 1

        full_text = extract_text_from_pdf(pdf_path)
        if not full_text.strip():
            print(f"  ⚠️  No text extracted — skipping")
            continue

        chunks = chunk_text(full_text, source=filename)
        print(f"  📦 {len(chunks)} chunks to embed")

        success_count = 0

        for chunk in chunks:
            embedding = get_embedding(chunk["text"])
            if embedding is None:
                print(f"\n🛑 Rate limit exhausted — stopping.")
                print(f"   Total chunks embedded: {doc_id}")
                print(f"   Run again tomorrow to resume.\n")
                return

            try:
                collection.add(
                    ids=[f"doc_{doc_id}"],
                    embeddings=[embedding],
                    documents=[chunk["text"]],
                    metadatas=[{
                        "source":      filename,
                        "category":    category,
                        "chunk_index": chunk["chunk_index"],
                        "word_start":  chunk["word_start"],
                        "word_end":    chunk["word_end"],
                    }]
                )
                doc_id        += 1
                success_count += 1
                time.sleep(1.2)  # safe delay for free tier

            except Exception as e:
                print(f"  ❌ ChromaDB error: {e}")
                continue

        print(f"  ✅ Done: {success_count}/{len(chunks)} chunks embedded")

    print(f"\n{'='*60}")
    print(f"✅ Ingestion complete!")
    print(f"   Total chunks in DB: {doc_id}")
    print(f"   New files processed: {new_files}")
    print(f"{'='*60}\n")


# ── Utility: Show DB Stats ────────────────────────────────────────────────────

def show_stats():
    """Print stats about the current ChromaDB collection."""
    client     = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    existing   = collection.get(include=["metadatas"])

    sources = {}
    for meta in existing["metadatas"]:
        src = meta.get("source", "unknown")
        cat = meta.get("category", "unknown")
        key = f"[{cat}] {src}"
        sources[key] = sources.get(key, 0) + 1

    print(f"\n📊 ChromaDB Stats — {COLLECTION_NAME}")
    print(f"   Total chunks: {collection.count()}")
    print(f"   Documents: {len(sources)}\n")
    for src, count in sorted(sources.items()):
        print(f"   {count:4d} chunks │ {src}")
    print()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        show_stats()
    else:
        ingest_pdfs()
        show_stats()