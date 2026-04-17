"""
PDF RAG Chat — lokal applikation
Brug: python rag_chat.py dokument.pdf
"""

import sys
import os
import argparse
import numpy as np
import faiss
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# ── PDF-læsning ──────────────────────────────────────────────────
import fitz  # PyMuPDF

# ── Embedding-model ──────────────────────────────────────────────
from sentence_transformers import SentenceTransformer


# ════════════════════════════════════════════════════════════════
#  LLM-ADAPTER  (skift udbyder ét sted)
# ════════════════════════════════════════════════════════════════
BRUG_GEMINI  = False
BRUG_OPENAI  = False
BRUG_MISTRAL = True
BRUG_GROK    = False

# Sæt din nøgle her — eller brug miljøvariabel (anbefalet)
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY",  "DIN_GEMINI_NØGLE")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY",  "DIN_OPENAI_NØGLE")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "DIN_MISTRAL_NØGLE")
GROK_API_KEY    = os.getenv("GROK_API_KEY",    "DIN_GROK_NØGLE")

_llm_client  = None
_llm_udbyder = None

def initialiser_llm():
    global _llm_client, _llm_udbyder

    if BRUG_GEMINI:
        from google import genai
        _llm_client  = genai.Client(api_key=GEMINI_API_KEY)
        _llm_udbyder = 'gemini'
        print("✓ Gemini klar (gemini-2.0-flash-lite)")

    elif BRUG_OPENAI:
        from openai import OpenAI
        _llm_client  = OpenAI(api_key=OPENAI_API_KEY)
        _llm_udbyder = 'openai'
        print("✓ OpenAI klar (gpt-4o-mini)")

    elif BRUG_MISTRAL:
        from mistralai import Mistral
        _llm_client  = Mistral(api_key=MISTRAL_API_KEY)
        _llm_udbyder = 'mistral'
        print("✓ Mistral klar (mistral-small-latest)")

    elif BRUG_GROK:
        from openai import OpenAI
        _llm_client  = OpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
        _llm_udbyder = 'grok'
        print("✓ Grok klar (grok-3-mini)")

    else:
        print("FEJL: Sæt én udbyder til True i rag_chat.py (linje ~20)")
        sys.exit(1)


def spørg_llm(prompt: str) -> str:
    """Universel adapter — virker uanset valgt udbyder."""
    if _llm_udbyder == 'gemini':
        svar = _llm_client.models.generate_content(
            model='gemini-2.0-flash-lite', contents=prompt)
        return svar.text

    elif _llm_udbyder == 'openai':
        svar = _llm_client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{'role': 'user', 'content': prompt}])
        return svar.choices[0].message.content

    elif _llm_udbyder == 'mistral':
        svar = _llm_client.chat.complete(
            model='mistral-small-latest',
            messages=[{'role': 'user', 'content': prompt}])
        return svar.choices[0].message.content

    elif _llm_udbyder == 'grok':
        svar = _llm_client.chat.completions.create(
            model='grok-3-mini',
            messages=[{'role': 'user', 'content': prompt}])
        return svar.choices[0].message.content


# ════════════════════════════════════════════════════════════════
#  PDF → CHUNKS
# ════════════════════════════════════════════════════════════════
def udtraek_pdf_tekst(filnavn: str) -> list[str]:
    """Returnerer liste af sider som tekst-strenge."""
    doc   = fitz.open(filnavn)
    sider = []
    for side in doc:
        tekst = side.get_text().strip()
        if tekst:
            sider.append(tekst)
    doc.close()
    return sider


def opdel_tekst(tekst: str, chunk_stoerrelse: int = 150, overlap: int = 30) -> list[str]:
    """Opdeler tekst i overlappende chunks (målt i ord)."""
    ord_liste = tekst.split()
    chunks    = []
    start     = 0
    while start < len(ord_liste):
        slut = start + chunk_stoerrelse
        chunks.append(" ".join(ord_liste[start:slut]))
        start += chunk_stoerrelse - overlap
    return chunks


# ════════════════════════════════════════════════════════════════
#  FAISS-INDEKS
# ════════════════════════════════════════════════════════════════
def byg_faiss_index(chunks: list[str], model: SentenceTransformer):
    """Omdanner chunks til vektorer og bygger FAISS-indeks."""
    vektorer = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    vektorer = vektorer.astype('float32')
    faiss.normalize_L2(vektorer)

    indeks = faiss.IndexFlatIP(vektorer.shape[1])  # Inner product = cosine efter normalisering
    indeks.add(vektorer)
    return indeks


def faiss_hent(spoergsmaal: str, docs: list[str], indeks,
               model: SentenceTransformer, top_k: int = 3) -> list[tuple]:
    """Finder de top_k mest relevante chunks."""
    vektor = model.encode([spoergsmaal], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(vektor)
    scores, indices = indeks.search(vektor, top_k)
    return [(scores[0][i], docs[indices[0][i]]) for i in range(top_k)]


# ════════════════════════════════════════════════════════════════
#  CHAT-LØKKE
# ════════════════════════════════════════════════════════════════
def kør_chat(pdf_sti: str):
    print(f"\n{'='*60}")
    print("  PDF RAG CHAT")
    print(f"{'='*60}")

    # 1. Indlæs PDF
    print(f"\nLæser: {pdf_sti}")
    sider = udtraek_pdf_tekst(pdf_sti)
    print(f"✓ {len(sider)} sider udtrukket")

    # 2. Chunk
    chunks = []
    for side_tekst in sider:
        chunks.extend(opdel_tekst(side_tekst, chunk_stoerrelse=150, overlap=30))
    print(f"✓ {len(chunks)} chunks oprettet")

    # 3. Embedding-model
    print("\nIndlæser embedding-model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Embedding-model klar")

    # 4. FAISS-indeks
    print("\nBygger FAISS-indeks...")
    indeks = byg_faiss_index(chunks, model)
    print(f"✓ Indeks bygget ({len(chunks)} vektorer)")

    # 5. Chat
    print(f"\n{'='*60}")
    print(f"  Klar! Chat med: {Path(pdf_sti).name}")
    print(f"  Sprogmodel: {_llm_udbyder.upper()}")
    print(f"  Skriv 'afslut' for at stoppe")
    print(f"{'='*60}\n")

    chat_historik = []

    while True:
        try:
            spoergsmaal = input("Du: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAfslutter...")
            break

        if spoergsmaal.lower() in ('afslut', 'quit', 'exit', 'q'):
            print("Chat afsluttet.")
            break

        if not spoergsmaal:
            continue

        # Hent relevante chunks
        top_docs = faiss_hent(spoergsmaal, chunks, indeks, model, top_k=3)
        kontekst = "\n\n".join([doc for _, doc in top_docs])

        # Inkluder nylig historik
        historik_tekst = ""
        if chat_historik:
            historik_tekst = "\nTidligere samtale:\n" + "\n".join(
                [f"Spørgsmål: {q}\nSvar: {s}" for q, s in chat_historik[-2:]]
            ) + "\n"

        prompt = (
            "Besvar spørgsmålet KUN ud fra den givne kontekst fra PDF-dokumentet.\n"
            "Hvis svaret ikke findes i konteksten, svar 'Det kunne jeg ikke finde i dokumentet'.\n"
            f"{historik_tekst}\n"
            f"Kontekst fra dokument:\n{kontekst}\n\n"
            f"Spørgsmål: {spoergsmaal}\nSvar:"
        )

        svar = spørg_llm(prompt)
        print(f"\nAssistent: {svar}\n")
        chat_historik.append((spoergsmaal, svar))


# ════════════════════════════════════════════════════════════════
#  INDGANG
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat med en lokal PDF via RAG")
    parser.add_argument("pdf", help="Sti til PDF-filen, fx: dokument.pdf")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"FEJL: Filen '{args.pdf}' blev ikke fundet.")
        sys.exit(1)

    initialiser_llm()
    kør_chat(args.pdf)