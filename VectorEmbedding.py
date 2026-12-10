from ollama import embeddings

response = embeddings(
    model='nomic-embed-text:latest',
    prompt='What is Artificial Intelligence?'
)

vector = response['embedding']

print(vector)
print("Number of values:", len(vector))
