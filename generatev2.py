import random
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

random.seed(42)
np.random.seed(42)

# =====================================
# TEMPLATE DATA
# =====================================
courses_data = {
    "Struktur Data": [
        {
            "question": "Jelaskan pengertian linked list",
            "reference_answer": (
                "Linked list adalah struktur data linear "
                "yang terdiri dari node dimana setiap node "
                "menyimpan data dan pointer ke node berikutnya."
            )
        },
        {
            "question": "Apa fungsi stack dalam struktur data",
            "reference_answer": (
                "Stack adalah struktur data LIFO "
                "dimana elemen terakhir masuk akan "
                "keluar pertama."
            )
        }
    ],
    "Web Programming": [
        {
            "question": "Apa fungsi HTML",
            "reference_answer": (
                "HTML digunakan untuk membangun "
                "struktur halaman web."
            )
        },
        {
            "question": "Jelaskan fungsi CSS",
            "reference_answer": (
                "CSS digunakan untuk mengatur "
                "tampilan dan layout halaman web."
            )
        }
    ]
}

# =====================================
# VARIATION GENERATOR
# =====================================
def generate_student_answer(reference):
    words = reference.split()

    mode = random.choice([
        "excellent",
        "good",
        "medium",
        "poor",
        "copy"
    ])

    if mode == "excellent":
        extra = random.choice([
            "Contohnya sering digunakan pada implementasi aplikasi.",
            "Struktur ini sangat penting dalam pemrograman.",
            "Biasanya digunakan dalam sistem komputer."
        ])
        return reference + " " + extra

    elif mode == "good":
        keep = random.sample(
            words,
            max(3, len(words) - 3)
        )
        return " ".join(keep)

    elif mode == "medium":
        keep = random.sample(
            words,
            max(3, len(words) // 2)
        )
        typo = random.choice([
            "jadi",
            "digunakan",
            "biasanya"
        ])
        return " ".join(keep) + " " + typo

    elif mode == "poor":
        return random.choice([
            "kurang paham",
            "struktur data penting",
            "digunakan di program",
            "untuk coding"
        ])

    else:
        return reference


# =====================================
# FEATURE SCORING
# =====================================
def similarity_score(reference, essay):
    vec = TfidfVectorizer()
    tfidf = vec.fit_transform([reference, essay])

    sim = cosine_similarity(
        tfidf[0:1],
        tfidf[1:2]
    )[0][0]

    return sim * 100


def rubric_score(question, reference, essay):
    essay_words = essay.lower().split()
    ref_words = reference.lower().split()
    q_words = question.lower().split()

    overlap = len(
        set(essay_words) &
        set(ref_words)
    )

    coverage = len(
        set(essay_words) &
        set(q_words)
    )

    vocab_diversity = (
        len(set(essay_words)) /
        max(len(essay_words), 1)
    ) * 100

    length_score = min(
        len(essay_words) * 3,
        100
    )

    score = (
        overlap * 5 +
        coverage * 10 +
        vocab_diversity * 0.2 +
        length_score * 0.2
    )

    return min(score, 100)


def final_scoring(question, reference, essay):
    sim = similarity_score(reference, essay)

    rub = rubric_score(
        question,
        reference,
        essay
    )

    coverage = min(
        len(
            set(question.lower().split()) &
            set(essay.lower().split())
        ) * 20,
        100
    )

    length = min(
        len(essay.split()) * 4,
        100
    )

    final = (
        0.4 * sim +
        0.3 * rub +
        0.2 * coverage +
        0.1 * length
    )

    noise = random.uniform(-3, 3)

    return max(0, min(100, final + noise))


# =====================================
# GENERATE 5000 DATA
# =====================================
rows = []

for _ in range(15000):
    course = random.choice(
        list(courses_data.keys())
    )

    item = random.choice(
        courses_data[course]
    )

    question = item["question"]
    reference = item["reference_answer"]

    essay = generate_student_answer(
        reference
    )

    score = final_scoring(
        question,
        reference,
        essay
    )

    rows.append({
        "course": course,
        "question": question,
        "reference_answer": reference,
        "essay_text": essay,
        "final_score": round(score, 2)
    })

df = pd.DataFrame(rows)

df.to_csv(
    "dataset02.csv",
    index=False
)

print(df.head())
print("Total rows:", len(df))