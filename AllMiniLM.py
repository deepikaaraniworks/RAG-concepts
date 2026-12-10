
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load Encoder model
print("Loading all-MiniLM model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Create ChromaDB client
client = chromadb.Client()

# 3. Create collection
collection = client.get_or_create_collection(
    name="student_knowledge"
)

# 4. Prepare documents
documents = [
    "Python is a popular programming language.",
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks.",
    "Cricket is a popular sport played worldwide.",
    "Java is an object-oriented programming language.",
    "Artificial intelligence enables machines to perform intelligent tasks."
]

ids = ["doc1", "doc2", "doc3", "doc4", "doc5", "doc6"]

# 5. Generate embeddings
print("Generating embeddings...")

embeddings = model.encode(documents).tolist()

# 6. Store documents and embeddings
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings
)

print("Documents stored in ChromaDB!")

# 7. Take user query
query = input("\nEnter your question: ")

# 8. Convert query into embedding
query_embedding = model.encode(query).tolist()

# 9. Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

# 10. Display results
print("\nMost relevant documents:")

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i+1}: {document}")
    print("Distance:", results["distances"][0][i])

