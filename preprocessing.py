import re
from PyPDF2 import PdfReader
import docx

def extract_text(file):
    filename = file.filename.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(file.file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    elif filename.endswith(".docx"):
        doc = docx.Document(file.file)
        return " ".join([para.text for para in doc.paragraphs])

    else:
        return file.file.read().decode("utf-8", errors="ignore")


def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s.]', '', text)
    return text


def split_sentences(text):
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    return [s for s in sentences if len(s) > 5]