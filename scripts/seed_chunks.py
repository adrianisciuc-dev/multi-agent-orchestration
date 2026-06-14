"""
Seed chunks în pgvector.

1. Parsează DOCX-uri
2. Chunk cu LLM
3. Embed + insert
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "skillab-py" / "src"))

from dotenv import load_dotenv
load_dotenv()

from skillab import get_llm
from database import transaction
from rag_service import RAGService

DOCS_DIR = Path(__file__).parent.parent / "data" / "documents"

CHUNK_PROMPT = """Analizează documentul și împarte-l în chunks pentru search.

DOCUMENT:
{text}

Returnează JSON cu chunks:
```json
{{"chunks": [
  {{"chunk_type": "header|paragraph|table", "content": "textul exact", "summary": "rezumat scurt"}}
]}}
```

REGULI:
- Păstrează content-ul COMPLET
- Max 10 chunks per document"""

# Deschide fiecare DOCX și scoate textul paragraf cu paragraf. Output: un string lung cu tot textul documentului.
def extract_text(path: Path) -> str:
    """Extrage text din DOCX."""
    from docx import Document    # Librăria care face efectiv citirea DOCX-ului 
    doc = Document(path)
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    return "\n\n".join(parts)

# Taie textul în chunks (cu LLM)
# Trimite textul la LLM și îi cere să-l împartă inteligent în bucăți. LLM-ul returnează JSON:
def chunk_document(llm, text: str) -> list[dict]:
    """Chunk document cu LLM."""
    prompt = CHUNK_PROMPT.format(text=text[:4000])
    response = llm.generate_sync([{"role": "user", "content": prompt}])

    try:
        match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        json_str = match.group(1) if match else response
        data = json.loads(json_str)
        return data.get("chunks", [])
    except:
        return [{"chunk_type": "document", "content": text[:1500], "summary": "Document complet"}]


def main():
    print("Seed chunks în pgvector")
    print("=" * 40)

# Caută toate .docx din data/documents/. Ca un ls *.docx.
    files = list(DOCS_DIR.glob("*.docx"))     
    if not files:
        print(f"Nu sunt documente în {DOCS_DIR}")
        print("Rulează: python scripts/generate_docs.py")
        return

    print(f"Găsite {len(files)} documente")

    llm = get_llm()
    total = 0

    with transaction() as db:
        rag = RAGService(db)

        # Verifică dacă există deja
        # Dacă mai există chunks vechi, le șterge. Ca un TRUNCATE TABLE înainte de reload.
        stats = rag.stats()
        if stats["total_chunks"] > 0:
            print(f"Există {stats['total_chunks']} chunks. Șterg...")
            from repositories import DocumentChunkRepository
            DocumentChunkRepository(db).delete_all()

        for path in files:                      # pentru fiecare fișier .docx
            print(f"\n{path.name}...")

            text = extract_text(path)           # ← AICI citește fișierul
            if len(text) < 50:
                print("  (prea scurt, skip)")
                continue

            chunks = chunk_document(llm, text)  # apoi trimite textul la LLM
            print(f"  {len(chunks)} chunks")
 # Inserează chunks + embeddings
 # generează embedding pentru fiecare chunk (text → vector 384 numere)
 # inserează în PostgreSQL cu pgvector
            if chunks:
                rag.add_chunks_batch(path.name, chunks)
                total += len(chunks)

    print(f"\n✓ {total} chunks inserate")


if __name__ == "__main__":
    main()
