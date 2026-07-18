import sys
import os
import fitz
import docx
import pytesseract
import requests
from bs4 import BeautifulSoup
from PIL import Image
import chromadb
from sentence_transformers import SentenceTransformer
import ollama
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QLineEdit, QTextEdit, QFileDialog,
    QMessageBox, QListWidgetItem
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QFont, QPainter, QColor, QLinearGradient, QBrush, QPen

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

_whisper_model = None
def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model

SUPPORTED_EXT = {
    "pdf": "📄", "docx": "📝",
    "png": "🖼️", "jpg": "🖼️", "jpeg": "🖼️",
    "mp3": "🎤", "wav": "🎤", "m4a": "🎤"
}

def extract_pdf(path):
    doc = fitz.open(path)
    return "".join(page.get_text() for page in doc)

def extract_docx(path):
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)

def extract_image(path):
    img = Image.open(path)
    return pytesseract.image_to_string(img)

def extract_audio(path):
    model = get_whisper_model()
    segments, _ = model.transcribe(path)
    return " ".join(seg.text for seg in segments)

def extract_from_url(url):
    response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    content_type = response.headers.get("Content-Type", "")

    if "application/pdf" in content_type or url.lower().endswith(".pdf"):
        temp_path = "temp_downloaded.pdf"
        with open(temp_path, "wb") as f:
            f.write(response.content)
        text = extract_pdf(temp_path)
        os.remove(temp_path)
        return text
    else:
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)

def chunk_text(text, chunk_size=300):
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


class IndexWorker(QThread):
    finished = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, filepaths, model, collection):
        super().__init__()
        self.filepaths = filepaths
        self.model = model
        self.collection = collection

    def run(self):
        all_chunks, all_metadatas = [], []
        existing_count = self.collection.count()

        for filepath in self.filepaths:
            is_url = filepath.startswith("http://") or filepath.startswith("https://")

            if is_url:
                name = filepath[:50]
                icon = "🌐"
                try:
                    self.progress.emit(f"{icon} Fetching {name}...")
                    text = extract_from_url(filepath)
                except Exception as e:
                    self.progress.emit(f"⚠️ Failed on {name}: {e}")
                    continue
            else:
                name = os.path.basename(filepath)
                ext = filepath.lower().split(".")[-1]
                icon = SUPPORTED_EXT.get(ext, "📄")

                try:
                    if ext == "pdf":
                        self.progress.emit(f"{icon} Reading {name}...")
                        text = extract_pdf(filepath)
                    elif ext == "docx":
                        self.progress.emit(f"{icon} Reading {name}...")
                        text = extract_docx(filepath)
                    elif ext in ("png", "jpg", "jpeg"):
                        self.progress.emit(f"{icon} Running OCR on {name}...")
                        text = extract_image(filepath)
                    elif ext in ("mp3", "wav", "m4a"):
                        self.progress.emit(f"{icon} Transcribing {name} (first run loads model)...")
                        text = extract_audio(filepath)
                    else:
                        continue
                except Exception as e:
                    self.progress.emit(f"⚠️ Failed on {name}: {e}")
                    continue

            chunks = chunk_text(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({"source": f"{icon} {name}"})

        if not all_chunks:
            self.finished.emit("No text extracted from selected files.")
            return

        self.progress.emit("🧠 Generating embeddings...")
        embeddings = self.model.encode(all_chunks).tolist()
        ids = [str(existing_count + i) for i in range(len(all_chunks))]

        self.collection.add(
            documents=all_chunks, embeddings=embeddings,
            metadatas=all_metadatas, ids=ids
        )
        self.finished.emit(f"✅ Indexed {len(all_chunks)} chunk(s) from {len(self.filepaths)} source(s).")


class QueryWorker(QThread):
    finished = pyqtSignal(str, str)

    def __init__(self, query, model, collection):
        super().__init__()
        self.query = query
        self.model = model
        self.collection = collection

    def run(self):
        query_embedding = self.model.encode([self.query]).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=3)

        if not results['documents'][0]:
            self.finished.emit("No documents indexed yet. Add and index files first.", "")
            return

        context = "\n".join(results['documents'][0])
        sources = list(set(m['source'] for m in results['metadatas'][0]))

        response = ollama.chat(model='llama3.2', messages=[
            {'role': 'user', 'content': f"Based on this context:\n{context}\n\nAnswer this question clearly and concisely: {self.query}"}
        ])
        self.finished.emit(response['message']['content'], ", ".join(sources))


class LogoWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(56, 56)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        gradient = QLinearGradient(0, 0, 56, 56)
        gradient.setColorAt(0, QColor("#6366F1"))
        gradient.setColorAt(1, QColor("#8B5CF6"))
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(0, 0, 56, 56)

        painter.setPen(QPen(QColor("white"), 2))
        painter.drawEllipse(28 - 4, 28 - 4, 8, 8)
        for dx, dy in [(-16, -10), (16, -10), (0, 16)]:
            painter.drawEllipse(28 + dx - 3, 28 + dy - 3, 6, 6)
            painter.drawLine(28, 28, 28 + dx, 28 + dy)


class OfflineRAGApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GPT Offline Mode")
        self.resize(880, 700)
        self.setAcceptDrops(True)

        self.model = None
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name="app_collection")
        self.loaded_files = []

        self.init_ui()
        self.load_model()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        central.setLayout(layout)

        header = QHBoxLayout()
        header.addWidget(LogoWidget())
        title_box = QVBoxLayout()
        title = QLabel("GPT Offline Mode")
        title.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        subtitle = QLabel("Multimodal Offline RAG · PDF · DOCX · Images · Voice · Web")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        layout.addLayout(header)

        self.status_label = QLabel("Loading embedding model...")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        file_row = QHBoxLayout()
        self.add_files_btn = QPushButton("＋ Add Files")
        self.add_files_btn.clicked.connect(self.add_files)
        self.index_btn = QPushButton("⚡ Index Files")
        self.index_btn.clicked.connect(self.index_files)
        self.index_btn.setEnabled(False)
        self.index_btn.setObjectName("primary")
        file_row.addWidget(self.add_files_btn)
        file_row.addWidget(self.index_btn)
        layout.addLayout(file_row)

        url_row = QHBoxLayout()
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Or paste a URL here (webpage or online PDF)...")
        self.add_url_btn = QPushButton("＋ Add URL")
        self.add_url_btn.clicked.connect(self.add_url_from_input)
        url_row.addWidget(self.url_input)
        url_row.addWidget(self.add_url_btn)
        layout.addLayout(url_row)

        hint = QLabel("Supports PDF, DOCX, PNG/JPG (OCR), MP3/WAV/M4A (voice), URLs (web) — drag & drop also works")
        hint.setObjectName("hint")
        layout.addWidget(hint)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(90)
        layout.addWidget(self.file_list)

        layout.addWidget(QLabel("Chat"))
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        layout.addWidget(self.chat_display)

        query_row = QHBoxLayout()
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("Ask a question about your documents...")
        self.query_input.returnPressed.connect(self.ask_question)
        self.ask_btn = QPushButton("Ask →")
        self.ask_btn.setObjectName("primary")
        self.ask_btn.clicked.connect(self.ask_question)
        self.ask_btn.setEnabled(False)
        query_row.addWidget(self.query_input)
        query_row.addWidget(self.ask_btn)
        layout.addLayout(query_row)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() or event.mimeData().hasText():
            event.acceptProposedAction()

    def dropEvent(self, event):
        mime = event.mimeData()

        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    path = url.toLocalFile()
                    ext = path.lower().split(".")[-1]
                    if ext in SUPPORTED_EXT and path not in self.loaded_files:
                        self.loaded_files.append(path)
                        icon = SUPPORTED_EXT[ext]
                        self.file_list.addItem(f"{icon} {os.path.basename(path)}")
                else:
                    web_url = url.toString()
                    self._add_url(web_url)
        elif mime.hasText():
            text = mime.text().strip()
            if text.startswith("http://") or text.startswith("https://"):
                self._add_url(text)

    def _add_url(self, web_url):
        if web_url not in self.loaded_files:
            self.loaded_files.append(web_url)
            self.file_list.addItem(f"🌐 {web_url[:60]}")

    def add_url_from_input(self):
        url = self.url_input.text().strip()
        if url.startswith("http://") or url.startswith("https://"):
            self._add_url(url)
            self.url_input.clear()
        else:
            QMessageBox.warning(self, "Invalid URL", "Please enter a valid URL starting with http:// or https://")

    def load_model(self):
        self.status_label.setText("Loading embedding model (first run may take a moment)...")
        QApplication.processEvents()
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.status_label.setText("✅ Ready. Add files or a URL to begin.")
        self.index_btn.setEnabled(True)
        self.ask_btn.setEnabled(True)

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select files", "",
            "Supported files (*.pdf *.docx *.png *.jpg *.jpeg *.mp3 *.wav *.m4a)"
        )
        for f in files:
            if f not in self.loaded_files:
                self.loaded_files.append(f)
                ext = f.lower().split(".")[-1]
                icon = SUPPORTED_EXT.get(ext, "📄")
                self.file_list.addItem(f"{icon} {os.path.basename(f)}")

    def index_files(self):
        if not self.loaded_files:
            QMessageBox.warning(self, "Nothing to index", "Add files or a URL first.")
            return

        self.index_btn.setEnabled(False)
        self.worker = IndexWorker(self.loaded_files, self.model, self.collection)
        self.worker.progress.connect(self.status_label.setText)
        self.worker.finished.connect(self.on_index_done)
        self.worker.start()

    def on_index_done(self, message):
        self.status_label.setText(message)
        self.index_btn.setEnabled(True)
        self.loaded_files = []
        self.file_list.clear()

    def ask_question(self):
        query = self.query_input.text().strip()
        if not query:
            return

        self.chat_display.append(f"<p><b style='color:#8B5CF6;'>You:</b> {query}</p>")
        self.query_input.clear()
        self.ask_btn.setEnabled(False)
        self.status_label.setText("🤔 Thinking...")

        self.query_worker = QueryWorker(query, self.model, self.collection)
        self.query_worker.finished.connect(self.on_answer)
        self.query_worker.start()

    def on_answer(self, answer, sources):
        self.chat_display.append(f"<p><b style='color:#10B981;'>Assistant:</b> {answer}</p>")
        if sources:
            self.chat_display.append(f"<p style='color:#888;font-size:11px;'>Sources: {sources}</p>")
        self.ask_btn.setEnabled(True)
        self.status_label.setText("✅ Ready.")


DARK_STYLE = """
QMainWindow, QWidget { background-color: #1A1A24; color: #E5E5E5; font-family: 'Segoe UI'; }
QLabel#subtitle { color: #9CA3AF; font-size: 12px; }
QLabel#hint { color: #6B7280; font-size: 11px; }
QLabel#status { color: #A5B4FC; font-size: 12px; padding: 4px 0; }
QPushButton { background-color: #2D2D3A; color: #E5E5E5; border: 1px solid #3F3F52; border-radius: 8px; padding: 10px 16px; font-size: 13px; }
QPushButton:hover { background-color: #3A3A4D; }
QPushButton#primary { background-color: #6366F1; border: none; font-weight: 600; }
QPushButton#primary:hover { background-color: #7C7FF5; }
QPushButton:disabled { background-color: #26262E; color: #555; }
QListWidget, QTextEdit, QLineEdit { background-color: #22222E; border: 1px solid #3F3F52; border-radius: 8px; padding: 8px; }
QLineEdit { padding: 10px; }
"""

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLE)
    window = OfflineRAGApp()
    window.show()
    sys.exit(app.exec())