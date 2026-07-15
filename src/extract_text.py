import fitz  # PyMuPDF
import os

def extract_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text.strip()

def extract_from_audio(audio_path):
    import whisper
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result["text"].strip()

def extract_from_text(raw_text):
    return raw_text.strip()