# PDF RAG Chat

Chat med dine lokale PDF-filer ved hjælp af RAG (Retrieval-Augmented Generation).

## Hvad det gør

1. Læser en PDF og opdeler den i chunks
2. Omdanner chunks til vektorer (embeddings)
3. Gemmer vektorer i et FAISS-indeks til hurtig søgning
4. Finder de mest relevante chunks til dit spørgsmål
5. Sender chunks + spørgsmål til en sprogmodel → svar

## Kom i gang

### 1. Installér afhængigheder

```bash
pip install -r requirements.txt
```

```bash
pip install "mistralai==1.6.0"
```

### 2. Vælg sprogmodel

Åbn `rag_chat.py` og sæt én udbyder til `True`:

```python
BRUG_GEMINI  = True   # ← vælg denne
BRUG_OPENAI  = False
BRUG_MISTRAL = False
BRUG_GROK    = False
```

| Udbyder | Model | Gratis? | Nøgle |
|---------|-------|---------|-------|
| Google Gemini | gemini-2.0-flash-lite | ✅ Ja | [aistudio.google.com](https://aistudio.google.com) |
| OpenAI | gpt-4o-mini | ❌ Billig | [platform.openai.com](https://platform.openai.com) |
| Mistral 🇫🇷 | mistral-small-latest | ✅ Prøveperiode | [console.mistral.ai](https://console.mistral.ai) |
| Grok (xAI) | grok-3-mini | ✅ Begrænset | [console.x.ai](https://console.x.ai) |

### 3. Sæt din API-nøgle

Anbefalet — brug miljøvariabel så nøglen ikke havner på GitHub:

### 3.5 installer dot-env for at bruge .env fil

installeres hvis du ønsker at bruge miljø variabler

```bash
pip install python-dotenv
```

### 4. Kør programmet

```bash
python rag_chat.py dokument.pdf
```

## Eksempel

```
$ python rag_chat.py årsrapport.pdf

Læser: årsrapport.pdf
✓ 42 sider udtrukket
✓ 318 chunks oprettet
Indlæser embedding-model...
✓ Embedding-model klar
Bygger FAISS-indeks...
✓ Indeks bygget (318 vektorer)

============================================================
  Klar! Chat med: årsrapport.pdf
  Sprogmodel: GEMINI
  Skriv 'afslut' for at stoppe
============================================================

Du: Hvad var omsætningen i 2023?
Assistent: Omsætningen i 2023 var 4,2 mia. kr., en stigning på 12% ...

Du: afslut
Chat afsluttet.
```

## Projektstruktur

```
pdf-rag-chat/
├── rag_chat.py        # Hovedprogram
├── requirements.txt   # Python-afhængigheder
└── README.md          # Denne fil
```

## Nøglebegreber

| Begreb | Hvad det gør |
|--------|-------------|
| **Embedding** | Omdanner tekst til en vektor der fanger betydning |
| **Cosine similarity** | Måler hvor relaterede to vektorer er (0–1) |
| **Chunking** | Opdeler lange dokumenter i søgbare stykker |
| **FAISS-indeks** | Hurtig vektorsøgning over tusindvis af chunks |
| **RAG-prompt** | Indsætter hentede chunks i sprogmodellens kontekst |
| **Adapter-mønster** | Én `spørg_llm()` funktion der virker med alle udbydere |