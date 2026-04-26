from flask import Flask, render_template_string, request
import requests

app = Flask(__name__)

API_URL = "https://hybridsys.ptov.my.id/v1/predict"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Hybrid AI Essay Scoring</title>
    <style>
        body { font-family: Arial; max-width: 800px; margin: 30px auto; line-height: 1.6; }
        .form-group { margin-bottom: 15px; }
        input, textarea, button { width: 100%; padding: 10px; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box; }
        textarea { height: 120px; }
        button { background: #007bff; color: white; cursor: pointer; border: none; font-size: 16px; }
        .result { border: 2px solid #28a745; padding: 15px; margin-top: 20px; background: #f8fff9; }
    </style>
</head>
<body>
    <h2>Hybrid AI Essay Scoring</h2>
    <form method="POST">
        <div class="form-group">
            <label>Mata Kuliah</label>
            <input type="text" name="course" required value="{{ request.form.get('course', '') }}">
        </div>
        <div class="form-group">
            <label>Pertanyaan</label>
            <input type="text" name="question" required value="{{ request.form.get('question', '') }}">
        </div>
        <div class="form-group">
            <label>Kunci Jawaban (Reference Answer)</label>
            <textarea name="reference_answer" required>{{ request.form.get('reference_answer', '') }}</textarea>
        </div>
        <div class="form-group">
            <label>Jawaban Mahasiswa (Essay Text)</label>
            <textarea name="essay" required>{{ request.form.get('essay', '') }}</textarea>
        </div>
        <button type="submit">Uji Penilaian</button>
    </form>

    {% if result %}
    <div class="result">
        <h3>Hasil Penilaian Otomatis</h3>
        <p><b>Final Score:</b> {{ result.score }}</p>
        <p><b>Semantic Similarity:</b> {{ result.similarity }}%</p>
        <p><b>Feedback AI:</b> {{ result.generative }}</p>
    </div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        # Payload sekarang lengkap dengan reference_answer
        payload = {
            "course": request.form["course"],
            "question": request.form["question"],
            "essay_text": request.form["essay"],
            "reference_answer": request.form["reference_answer"]
        }

        try:
            # Menaikkan timeout karena CPU butuh waktu proses
            response = requests.post(API_URL, json=payload, timeout=60)
            api_result = response.json()

            result = {
                "score": api_result.get("score", "-"),
                "similarity": api_result.get("similarity", "-"),
                "rubric": api_result.get("rubric_score", "-"),
                "generative": api_result.get("generative_score", "-")
            }
        except Exception as e:
            result = {"score": "ERROR", "similarity": str(e)}

    return render_template_string(HTML_TEMPLATE, result=result)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=6869)