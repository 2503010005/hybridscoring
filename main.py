from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
import os
import requests
import json
import re
import asyncio

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.preprocessing.sequence import pad_sequences
from difflib import get_close_matches
from fastapi.middleware.cors import CORSMiddleware

AI_API_URL = "https://qwen.ptov.my.id/api/ask"
AI_Model = "plus"  # Atau model lain yang tersedia di API QWEN

# AI_Model = "flash"  # Atau model lain yang tersedia di API Gemini
# AI_Model = "pro"  # Atau model lain yang tersedia di API Gemini
# AI_Model = "plus"  # Atau model lain yang tersedia di API QWEN
# AI_Model = "turbo"  # Atau model lain yang tersedia di API QWEN

app = FastAPI(title="AES API", version="1.0")

# ==========================
# LOAD MODEL & TOKENIZER
# ==========================

## model = tf.keras.models.load_model("model/aes_model.h5")
# model = tf.keras.models.load_model("model/aes_model_clean.keras")
model = tf.keras.models.load_model(
    "model/aes_model.keras",
    compile=False
)


with open("tokenizer/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# load reference answer
def load_all_datasets(folder="data"):
    all_data = []
    
    for file in os.listdir(folder):
        if file.endswith(".csv"):
            path = os.path.join(folder, file)
            df = pd.read_csv(path)
            
            # tambahkan nama dataset
            df["dataset_source"] = file
            
            all_data.append(df)
    
    if not all_data:
        return pd.DataFrame()
    
    print("DEBUG Load Dataset: ",all_data)
    return pd.concat(all_data, ignore_index=True)

# load semua dataset
ref_data = load_all_datasets()

max_length = 200


# ==========================
# REQUEST SCHEMA
# ==========================

class EssayRequest(BaseModel):
    course: str = "Struktur Data"
    question: str
    reference_answer: str
    essay_text: str


# ==========================
# HELPER FUNCTION
# ==========================

def get_reference_answer(topic):
    topic = topic.strip().lower()
    ref_data = load_all_datasets()
    
    ref_data["topic_clean"] = ref_data["course"].astype(str).str.strip().str.lower()
    
    result = ref_data[ref_data["topic_clean"] == topic]
    
    if result.empty:
        return None
    
    return result.iloc[0]["reference_answer"]


def calculate_similarity(reference, essay):
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([reference, essay])
    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return similarity


def preprocess_text(essay):
    seq = tokenizer.texts_to_sequences([essay])
    
    pad = pad_sequences(
        seq,
        maxlen=max_length,
        padding="post"
    )
    
    return np.asarray(pad).astype("int32")


def kategori_similarity(sim):
    if sim < 0.30:
        return "Tidak relevan"
    elif sim < 0.50:
        return "Kurang relevan"
    elif sim < 0.70:
        return "Cukup relevan"
    elif sim < 0.85:
        return "Relevan"
    else:
        return "Sangat relevan"


def kategori_score(score):
    if score < 2:
        return "Kurang baik"
    elif score < 3:
        return "Cukup"
    elif score < 4:
        return "Baik"
    else:
        return "Sangat baik"


# ==========================
# API ENDPOINT
# ==========================

@app.get("/")
def root():
    return {"message": "AES API Running"}

@app.get("/v1")
def root():
    return {"message": "AES API Running V1"}

@app.get("/v1/topics")
def get_topics():
    print(ref_data)
    topics = ref_data["course"].dropna().unique().tolist()
    
    return {
        "total": len(topics),
        "topics": topics
    }

def build_combined_input(course, question, reference, essay):
    return (
        f"COURSE: {course} "
        f"QUESTION: {question} "
        f"REFERENCE: {reference} "
        f"ESSAY: {essay}"
    )

def dss_score(similarity, rubric, essay):
    length = min(len(essay.split()) * 4, 100)

    final = (
        0.4 * (similarity * 100) +
        0.4 * rubric +
        0.2 * length
    )

    return max(0, min(100, final))

def rubric_score(question, reference, essay):
    essay_words = essay.lower().split()
    ref_words = reference.lower().split()
    q_words = question.lower().split()

    overlap = len(set(essay_words) & set(ref_words))
    coverage = len(set(essay_words) & set(q_words))

    vocab_diversity = (
        len(set(essay_words)) /
        max(len(essay_words), 1)
    ) * 100

    length_score = min(len(essay_words) * 3, 100)

    score = (
        overlap * 5 +
        coverage * 10 +
        vocab_diversity * 0.2 +
        length_score * 0.2
    )

    return min(score, 100)

def ai_generate_feedback(question, reference, essay):

    prompt = f"""
Anda adalah dosen penilai esai.

Berikan penilaian berbasis kualitas jawaban mahasiswa.

Pertanyaan:
{question}

Jawaban Referensi:
{reference}

Jawaban Mahasiswa:
{essay}

Penilaian berdasarkan:
- Kesesuaian konsep
- Kelengkapan jawaban
- Kejelasan penjelasan

WAJIB OUTPUT JSON SAJA TANPA PENJELASAN TAMBAHAN:

{{
    "score": 0-100,
    "feedback": "penjelasan singkat",
    "suggestion": "saran perbaikan"
}}
"""

    result = ask_ai(prompt)

    if result["status"] != "ok":
        return {
            "score": 40,
            "feedback": "AI error fallback",
            "suggestion": ""
        }

    raw = result["response"]

    # ======================
    # CLEAN JSON (ANTI ERROR)
    # ======================
    try:
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            raise ValueError("No JSON found")

        return {
            "score": parsed.get("score", 70),
            "feedback": parsed.get("feedback", ""),
            "suggestion": parsed.get("suggestion", "")
        }

    except:
        return {
            "score": 70,
            "feedback": raw,
            "suggestion": ""
        }
    
def ask_ai(prompt=""):

    try:
        response = requests.post(
            AI_API_URL,
            json={
                "prompt": prompt,
                "model": AI_Model
            },
            timeout=40
        )

        if response.status_code != 200:
            return {
                "status": "error",
                "message": f"HTTP Error {response.status_code}",
                "raw": response.text
            }

        data = response.json()

        print("Data AI Generative", data)

        return {
            "status": "ok",
            "agentID": data.get("agentID"),
            "agent": data.get("agent"),
            "model": data.get("model"),
            "response": data.get("response"),
            "error": data.get("error"),
            "timestamp": data.get("timestamp")
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

# Fungsi Helper untuk Ekstraksi Skor
def extract_score_from_text(text: str) -> int:
    match = re.search(r'(?:Skor|Nilai|Score):\s*(\d+)', text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    
    # Fallback cari angka pertama 0-100
    nums = re.findall(r'\b\d{1,3}\b', text)
    for n in nums:
        if 0 <= int(n) <= 100:
            return int(n)
    return 0

@app.post("/v1/predict")
async def predict(request: EssayRequest):
    # Prompt Engineering untuk Gemini
    prompt = f"""
    Evaluasi Jawaban Mahasiswa secara Semantik.
    Pertanyaan: {request.question}
    Kunci Jawaban: {request.reference_answer}
    Jawaban Mahasiswa: {request.essay_text}

    Berikan penilaian objektif dalam format:
    Skor: [0-100]
    Feedback: [Alasan singkat]
    """

    print(prompt)

    try:
        # Menjalankan request ke Gemini secara non-blocking
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, lambda: requests.post(
            AI_API_URL, 
            json={"prompt": prompt, "model": AI_Model},
            timeout=30
        ))

        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="AI API Error")

        ai_response = response.json().get("response", "")
        score = extract_score_from_text(ai_response)

        print("AI Response:", ai_response)

        return {
            "status": "success",
            "course": request.course,
            "score": score,
            "similarity": score,
            "details": ai_response,
            "engine": AI_Model
        }

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="AI Response Timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==========================
# WEBHOOK n8n
# ==========================

@app.post("/v1/webhook/n8n")
def webhook_n8n(request: EssayRequest):

    result = predict(request)

    return {
        "status": "processed",
        "result": result
    }


# ==========================
# HEALTH CHECK
# ==========================

@app.get("/v1/status")
def health():
    return {"status": "ok"}


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Atau domain react kamu
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=6868, reload=True)