import faiss
import numpy as np
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read document
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
chunks = splitter.split_text(text)

# Create embeddings for all chunks
embeddings = []

for chunk in chunks:
    embedding = ollama.embeddings(
        model="nomic-embed-text",
        prompt=chunk
    )["embedding"]
    embeddings.append(embedding)

# Convert to NumPy float32 array
embedding_matrix = np.array(embeddings, dtype="float32")

# Create FAISS index
dimension = embedding_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix)

print(f"Documents indexed! Total chunks: {len(chunks)}")

# Save index
faiss.write_index(index, "faiss_index.bin")

# Ask a question
question = input("Ask a question: ")

# Embed the question
query_embedding = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)["embedding"]

query_vector = np.array([query_embedding], dtype="float32")

# Search top 2 similar chunks
distances, indices = index.search(query_vector, k=2)

# Retrieve relevant chunks
context = "\n".join([chunks[i] for i in indices[0]])

# Create prompt
prompt = f"""
Answer using the context below.

Context:
{context}

Question:
{question}
"""

# Generate answer with Ollama
response = ollama.chat(
    model="llama3.2:latest",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\nAnswer:\n")
print(response["message"]["content"])