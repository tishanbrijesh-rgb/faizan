from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import time

from preprocessing import preprocess, split_sentences, extract_text
from kmp import kmp_search
from ai_model import encode, similarity_emb

app = FastAPI()
templates = Jinja2Templates(directory="templates")


def quick_similarity(s1, s2):
    words1 = set(s1.split())
    words2 = set(s2.split())
    return len(words1 & words2) / (len(words1) + 1)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/check", response_class=HTMLResponse)
async def check(
    request: Request,
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: float = Form(0.7)
):

    start = time.time()

    doc1 = preprocess(extract_text(file1))
    doc2 = preprocess(extract_text(file2))

    sentences1 = split_sentences(doc1)
    sentences2 = split_sentences(doc2)

    # 🔥 Precompute embeddings
    embeddings2 = [(s2, encode(s2)) for s2 in sentences2]

    results = []
    exact_matches = 0
    semantic_matches = 0

    for s1 in sentences1:

        # EXACT MATCH
        if kmp_search(doc2, s1):
            results.append(("EXACT", s1, s1, 1.0))
            exact_matches += 1
            continue

        emb1 = encode(s1)
        found = False

        for s2, emb2 in embeddings2:

            if quick_similarity(s1, s2) < 0.2:
                continue

            if abs(len(s1) - len(s2)) > 30:
                continue

            sim = similarity_emb(emb1, emb2)

            if sim > threshold:
                results.append(("SIMILAR", s1, s2, round(sim, 2)))
                semantic_matches += 1
                found = True
                break

        if not found:
            results.append(("NONE", s1, "", 0))

    # 🔥 Sort by confidence
    results.sort(key=lambda x: x[3], reverse=True)

    total = len(sentences1) if sentences1 else 1

    score = ((exact_matches * 1.0) + (semantic_matches * 0.8)) / total * 100
    score = round(score, 2)

    # Risk level
    if score > 70:
        level = "HIGH"
    elif score > 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    processing_time = round(time.time() - start, 2)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "results": results,
        "score": score,
        "level": level,
        "total_sentences": total,
        "exact": exact_matches,
        "semantic": semantic_matches,
        "processing_time": processing_time,
        "threshold": threshold
    })