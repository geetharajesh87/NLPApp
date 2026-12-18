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

## Corpus status
The repository includes a local corpus in [`../corpus/`](../corpus/): five PDFs, two PNG page images, one TXT file, and one CSV file. The PDFs were parsed and their titles and page counts checked; the PNGs were decoded and visually checked. The acquisition manifest at [`../cybersecurity_corpus_acquisition_pack/dataset_manifest.csv`](../cybersecurity_corpus_acquisition_pack/dataset_manifest.csv) records actual filenames, statuses, local file dates, and verification notes. Planned items not present in the corpus remain marked as not acquired or created. The manifest dates reflect local file creation dates where verified, not necessarily the original source download time. Upload additional PDF, TXT, CSV, PNG, or JPG files using the sidebar; CSV uploads require named headers and are indexed as labeled rows.

## Algorithm
PDF text extraction with OCR fallback for pages with little text, UTF-8 TXT decoding, CSV rows labeled with their column headers, and OCR for PNG/JPG images; 500-word chunks with 100-word overlap (CSV chunks can be shorter); MiniLM embeddings retrieve the top-k candidates using Chroma cosine distance. The DeBERTa cross-encoder then grades each candidate using its entailment score, with a default relevance threshold of **0.60** (adjustable in the sidebar); grading is not based on cosine similarity. If too few chunks are relevant, the query is rewritten for up to 1-3 retries. Ollama generates an evidence-only answer. Claim verification checks each citation against only the corresponding cited evidence chunk, at an entailment threshold of 0.60; unsupported claims and citation markers are removed. Note: 500 is **words**, not tokens. Cross-encoder entailment is a fallible heuristic, not proof of factual correctness.

## Tests
`pytest -q` covers chunk overlap, CSV parsing and short-row indexing, cross-encoder grading, citation-to-source verification and filtering, and audit serialization. Model and storage behavior is stubbed in these focused tests; they do not download model weights or call Ollama. Running the application still requires the installed dependencies and a local Ollama service.

## Security / limitations
Treat uploads as untrusted; do not deploy publicly without authentication, file-size limits, malware scanning, and access controls. Uploaded content can contain prompt injection. OCR and NLI can fail. Citation markers in retained sentences should be reviewed manually. The system never claims external CVE updates unless uploaded evidence contains them.
