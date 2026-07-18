GPT Offline Mode 🔒🤖

A fully offline, multimodal Retrieval-Augmented Generation (RAG) system that ingests PDFs, DOCX files, images, voice recordings, and even web content — then lets you ask natural language questions across all of it. No internet required for AI inference. No API keys. No data leaves your machine.

Built as a course project for Natural Language Processing (NLP).

![alt text](<Screenshot (207).png>)

✨ Features


📄 PDF & DOCX ingestion — extracts and indexes text from documents
🖼️ Image OCR — reads text out of photos, scans, and screenshots
🎤 Voice transcription — converts speech recordings into searchable text
🌐 Web content ingestion — optionally pull in webpages or online PDFs via URL
🧠 Unified semantic search — all formats indexed into one vector database, searchable together
💬 Local LLM Q&A — ask questions in plain English, get grounded answers generated entirely on-device
🖥️ Native desktop app — clean PyQt6 interface, drag-and-drop support


🧩 Why offline?

Most RAG/AI tools depend on constant internet access and cloud APIs. This project explores what's possible when the entire pipeline — embeddings, vector search, and LLM inference — runs locally, making it suitable for:


Low-connectivity or air-gapped environments
Privacy-sensitive documents that shouldn't leave the device
Reducing dependency on paid cloud APIs


🛠️ Tech Stack

ComponentToolLocal LLMOllama running llama3.2Embeddingssentence-transformers (all-MiniLM-L6-v2)Vector databaseChromaDBPDF extractionPyMuPDF (fitz)DOCX extractionpython-docxOCR (images)Tesseract via pytesseractSpeech-to-textfaster-whisperWeb contentrequests + BeautifulSoupDesktop UIPyQt6

📐 Architecture

                 ┌─────────────────────────────────────┐
                 │           Input Sources              │
                 │  PDF · DOCX · Images · Voice · URLs   │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │      Format-specific extractors       │
                 │  PyMuPDF · python-docx · Tesseract ·  │
                 │       faster-whisper · BeautifulSoup   │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │         Chunking + Embedding          │
                 │        (sentence-transformers)        │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │        ChromaDB (vector store)        │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │   Query → Semantic Retrieval → LLM    │
                 │        (Ollama · llama3.2)            │
                 └───────────────┬───────────────────────┘
                                 ▼
                 ┌─────────────────────────────────────┐
                 │      Answer displayed in PyQt6 UI      │
                 └─────────────────────────────────────┘

🚀 Getting Started

Prerequisites


Python 3.10+ (tested on 3.14)
Ollama installed, with a model pulled:


bash  ollama pull llama3.2


Tesseract OCR installed (Windows default path: C:\Program Files\Tesseract-OCR\tesseract.exe)
FFmpeg installed and on your PATH (required by faster-whisper)


Installation

git clone https://github.com/sahasrareddy656-lgtm/Offline-RAG-Assistant.git
cd Offline-RAG-Assistant
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt


Note: Update the Tesseract path in app.py if it's installed somewhere other than the Windows default.



Running the app

bashpython app.py

📖 Usage


Click Add Files to select PDF/DOCX/image/audio files, or paste a URL and click Add URL
Click Index Files to process and embed everything into the local vector store
Type a question in the chat box and hit Ask
The app retrieves the most relevant chunks across all your sources and generates an answer using the local LLM


🔭 Future Work


Package as a standalone .exe for easier distribution
Explore lightweight on-device models for mobile deployment
Improve chunking strategy (semantic/sentence-aware chunking instead of fixed word count)
Add support for more file types (CSV, PPTX)
Multi-turn conversational memory


📝 License

This project was built for academic purposes as part of an NLP course assignment.

🙋 Author

Madupu Sahasra
B.Tech CSE (Data Science), JB Institute of Engineering and Technology (JBIET)
LinkedIn{https://www.linkedin.com/in/sahasra-madupu-4a864936b?utm_source=share_via&utm_content=profile&utm_medium=member_android}
Github{https://github.com/sahasrareddy656-lgtm}
