from flask import Flask, render_template, request, jsonify
import os
from PyPDF2 import PdfReader
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "tinyllama"

# 🔥 Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Global storage
chunks = []
index = None

# 📄 Read PDF
def read_pdf(filepath):
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# ✂️ Split text into chunks
def split_text(text, chunk_size=300):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

@app.route("/")
def home():
    return render_template("index.html")

# 📂 Upload & process PDF
@app.route("/upload", methods=["POST"])
def upload():
    global chunks, index

    file = request.files["file"]

    if not file:
        return jsonify({"message": "No file uploaded"})

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Extract text
    text = read_pdf(filepath)

    if text.strip() == "":
        return jsonify({"message": "Empty PDF!"})

    # Split into chunks
    chunks = split_text(text)

    # Convert to embeddings
    embeddings = embed_model.encode(chunks)

    # Store in FAISS
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return jsonify({"message": "✅ PDF processed successfully!"})

# 💬 Ask question
@app.route("/ask", methods=["POST"])
def ask():
    global chunks, index

    try:
        data = request.json
        question = data.get("question", "")

        if question == "":
            return jsonify({"answer": "❌ Please ask a question!"})

        if index is None:
            return jsonify({"answer": "⚠️ Upload a PDF first!"})

        # Convert question to embedding
        q_embedding = embed_model.encode([question])

        # Search top 3 relevant chunks
        D, I = index.search(np.array(q_embedding), k=3)

        relevant_text = "\n".join([chunks[i] for i in I[0]])

        prompt = f"""
        You are a smart study assistant.

        Answer ONLY from the given context.
        If answer is not found, say "Not in notes".

        Context:
        {relevant_text}

        Question:
        {question}
        """

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            }
        )

        result = response.json()

        return jsonify({
            "answer": result.get("response", "No response")
        })

    except Exception as e:
        return jsonify({"answer": "❌ Error: " + str(e)})

if __name__ == "__main__":
    app.run(debug=True)