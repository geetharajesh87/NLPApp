# CyberShield-RAG | Group 128

## Requirements
Python 3.10-3.12, Tesseract OCR installed on PATH, and Ollama running locally. First startup downloads embedding and NLI models from Hugging Face; an internet connection is required for that first download.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.1:8b
ollama serve
streamlit run app.py
```
On Ubuntu: `sudo apt install tesseract-ocr`. On Windows install Tesseract and add its binary directory to PATH. Ollama runs in a separate terminal. For lower RAM, use `ollama pull llama3.2:3b` and change the sidebar model.

## Recreate corpus
Download public threat reports and advisories from CISA/NIST, obtain permission for third-party content, and save 2 long PDF, 3 short PDF, 3 TXT, and 2 scanned PNG/JPG documents. You can also bulk upload CSV files with a header row; each row is indexed as labeled text. Use sidebar bulk upload. The repository intentionally does not claim that a public corpus has been downloaded or evaluated. Keep source URL, download date, and publication date in your own dataset manifest.

## Algorithm
PDF text extraction with OCR fallback, TXT decoding, CSV rows serialized with their column headers, and image OCR; 500-word chunks with 100-word overlap; MiniLM embeddings, Chroma cosine similarity, top-k 5; threshold 0.35; rewrite when fewer than two relevant chunks; max 1-3 retries; Ollama evidence-only answer; DeBERTa NLI claim checks at entailment 0.60; unsupported sentences removed. Note: 500 is **words**, not tokens. Cosine relevance is not a calibrated probability. NLI is a fallible proxy, not a proof of factual correctness.

## Tests
`pytest -q` tests pure chunking and audit serialization. Full model integration requires installed dependencies, cached model weights, and Ollama.

## Security / limitations
Treat uploads as untrusted; do not deploy publicly without authentication, file-size limits, malware scanning, and access controls. Uploaded content can contain prompt injection. OCR and NLI can fail. Citation markers in retained sentences should be reviewed manually. The system never claims external CVE updates unless uploaded evidence contains them.
