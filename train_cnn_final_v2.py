import os
import pickle
import numpy as np
import pandas as pd
import ollama
import re
import time
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, MaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==========================
# 1. CONFIGURATION
# ==========================
MAX_WORDS = 15000
MAX_LEN = 300
EMBED_DIM = 128
EPOCHS = 25
BATCH_SIZE = 32
N_SAMPLES_AI = 50

client = ollama.Client(
    host='http://127.0.0.1:11434'
    # host='https://gemini.ptov.my.id' --- IGNORE ---
    # host='https://qwen.ptov.my.id' --- IGNORE ---
    # host='https://ollama.ptov.my.id' --- IGNORE ---
)

# Setup Directory Kaggle/Local
OUTPUT_DIR = "model"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ==========================
# 2. CORE FUNCTIONS
# ==========================
def get_AI_score(essay, reference, course):
    prompt = f"""
Anda adalah dosen mata kuliah {course}.

Beri skor 0-100 berdasarkan:
1. kesesuaian konsep
2. kelengkapan jawaban
3. relevansi dengan kunci
4. struktur penjelasan

Kunci jawaban:
{reference}

Jawaban mahasiswa:
{essay}

Balas HANYA angka skor tanpa teks lain.
Contoh: 78
"""

    try:
        response = client.chat(
            model='gemma4:31b-cloud',
            messages=[
                {
                    'role': 'user',
                    'content': prompt
                }
            ],
            stream=False
        )

        ai_response = response['message']['content'].strip()

        match = re.search(r'\d+', ai_response)

        if match:
            score = int(match.group())
            return max(0, min(score, 100))

        return None

    except Exception as e:
        print(f"AI scoring error: {e}")
        return None

def rubric_score_logic(question, reference, essay):
    essay_words = str(essay).lower().split()
    ref_words = str(reference).lower().split()
    overlap = len(set(essay_words) & set(ref_words))
    score = (overlap * 10) + (len(essay_words) * 0.5)
    return min(score, 100)

# ==========================
# 3. DATA PREPARATION (Multi-File Load)
# ==========================
print("Loading datasets from folder 'data'...")

# Mengambil semua list file CSV
files = [f for f in os.listdir('data') if f.endswith('.csv')]

if not files:
    print("Peringatan: Tidak ada file CSV ditemukan di folder 'data'!")
else:
    # Membaca dan menggabungkan semua file sekaligus
    df_list = []
    for f in files:
        temp_df = pd.read_csv(os.path.join('data', f))
        df_list.append(temp_df)
    
    # Gabungkan semua dan hapus baris yang kosong (NaN)
    df = pd.concat(df_list, ignore_index=True).dropna()

    print(f"Berhasil menggabungkan {len(files)} file.")
    print(f"Total baris setelah cleaning: {len(df)}")

print("Step 1: Calculating Statistical Features...")
vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df["reference_answer"].tolist() + df["essay_text"].tolist())
ref_vec = tfidf_matrix[:len(df)]
ess_vec = tfidf_matrix[len(df):]

df['sim_feat'] = [cosine_similarity(ref_vec[i], ess_vec[i])[0][0] for i in range(len(df))]
df['rubric_feat'] = df.apply(lambda r: rubric_score_logic(r['question'], r['reference_answer'], r['essay_text']), axis=1)

print("Step 2: Smart Sampling via GENERATIVE AI API...")
df['score_bin'] = pd.cut(df['final_score'], bins=5, labels=False)
sample_indices = df.groupby('score_bin', group_keys=False).apply(lambda x: x.sample(n=min(len(x), N_SAMPLES_AI//5))).index
df['gen_score'] = np.nan

for idx in sample_indices:
    df.at[idx, 'gen_score'] = get_AI_score(df.loc[idx, 'essay_text'], df.loc[idx, 'reference_answer'], df.loc[idx, 'course'] if 'course' in df.columns else "Umum")
    print(f"Index {idx} divalidasi GENERATIVE AI. Skor: {df.at[idx, 'gen_score']} (Original: {df.loc[idx, 'final_score']})")
    time.sleep(0.8)

print("Step 3: Advanced Proxy Filling (Linear Regression)...")
has_gen = df['gen_score'].notna()
no_gen = df['gen_score'].isna()

proxy_model = LinearRegression()
proxy_model.fit(df.loc[has_gen, ['sim_feat', 'rubric_feat']], df.loc[has_gen, 'gen_score'])
df.loc[no_gen, 'gen_score'] = np.clip(proxy_model.predict(df.loc[no_gen, ['sim_feat', 'rubric_feat']]), 0, 100)
print(f"Proxy R2 Score: {proxy_model.score(df.loc[has_gen, ['sim_feat', 'rubric_feat']], df.loc[has_gen, 'gen_score']):.4f}")

# ==========================
# 4. NEURAL NETWORK PREPARATION
# ==========================
print("Preparing Tensors...")
combined_text = "COURSE: " + df["course"] + " REF: " + df["reference_answer"] + " ESSAY: " + df["essay_text"]
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(combined_text)
X_text = pad_sequences(tokenizer.texts_to_sequences(combined_text), maxlen=MAX_LEN, padding="post")

X_sim = df['sim_feat'].values.reshape(-1, 1).astype("float32")
X_rub = (df['rubric_feat'].values / 100.0).reshape(-1, 1).astype("float32")
X_gen = (df['gen_score'].values / 100.0).reshape(-1, 1).astype("float32")
y = (df['final_score'].values / 100.0).astype("float32")

(X_train_text, X_test_text, X_train_sim, X_test_sim, 
 X_train_rub, X_test_rub, X_train_gen, X_test_gen, y_train, y_test) = train_test_split(
    X_text, X_sim, X_rub, X_gen, y, test_size=0.2, random_state=42
)

# ==========================
# 5. MODEL ARCHITECTURE (Enhanced)
# ==========================
text_input = Input(shape=(MAX_LEN,), name="text_in")
sim_input = Input(shape=(1,), name="sim_in")
rub_input = Input(shape=(1,), name="rub_in")
gen_input = Input(shape=(1,), name="gen_in")

x = Embedding(MAX_WORDS, EMBED_DIM)(text_input)
x = Conv1D(128, 5, activation="relu")(x)
x = MaxPooling1D(2)(x)
x = Bidirectional(LSTM(64, return_sequences=True))(x)
x = Bidirectional(LSTM(32))(x)

merged = Concatenate()([x, sim_input, rub_input, gen_input])
x = Dense(256, activation="relu")(merged)
x = Dropout(0.5)(x) # Dropout disesuaikan untuk kestabilan
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(1)(x)

model = Model(inputs=[text_input, sim_input, rub_input, gen_input], outputs=output)
model.compile(optimizer=Adam(0.0005), loss=Huber(), metrics=["mae"])

# ==========================
# 6. TRAINING
# ==========================
print("Starting Training...")
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
]

history = model.fit(
    [X_train_text, X_train_sim, X_train_rub, X_train_gen], y_train,
    validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks
)

# ==========================
# 7. EVALUATION & VISUALIZATION
# ==========================
print("\n--- EVALUATION RESULTS ---")
pred = model.predict([X_test_text, X_test_sim, X_test_rub, X_test_gen]).flatten() * 100
y_actual = y_test * 100

mse = mean_squared_error(y_actual, pred)
mae = mean_absolute_error(y_actual, pred)
r2 = r2_score(y_actual, pred)

print(f"MSE  : {mse:.4f}")
print(f"RMSE : {np.sqrt(mse):.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R2   : {r2:.4f}")

# Plotting Results
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss Path')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(y_actual, pred, alpha=0.5)
plt.plot([0, 100], [0, 100], '--r') # Garis ideal
plt.title('Actual vs Predicted')
plt.xlabel('Actual Score')
plt.ylabel('Predicted Score')
plt.show()

# Save results
model.save(f"{OUTPUT_DIR}/hybrid_aes_v22.keras")
with open(f"{OUTPUT_DIR}/tokenizer_v22.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
with open(f"{OUTPUT_DIR}/vectorizer_v22.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open(f"{OUTPUT_DIR}/proxy_model_v22.pkl", "wb") as f:
    pickle.dump(proxy_model, f)

print(f"\nTraining Selesai. Semua file tersimpan di folder '{OUTPUT_DIR}'")