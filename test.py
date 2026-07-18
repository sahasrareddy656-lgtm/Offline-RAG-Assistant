import chromadb
from sentence_transformers import SentenceTransformer
import ollama

print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Setting up ChromaDB...")
client = chromadb.Client()
collection = client.create_collection(name="test_collection")

docs = ["The cat sat on the mat.", "Ollama runs LLMs locally.", "RAG combines retrieval and generation."]
embeddings = model.encode(docs).tolist()

collection.add(
    documents=docs,
    embeddings=embeddings,
    ids=["1", "2", "3"]
)

query = "What is RAG?"
query_embedding = model.encode([query]).tolist()
results = collection.query(query_embeddings=query_embedding, n_results=1)
retrieved_text = results['documents'][0][0]

print(f"\nRetrieved: {retrieved_text}")

response = ollama.chat(model='llama3.2', messages=[
    {'role': 'user', 'content': f"Based on this context: '{retrieved_text}', answer: {query}"}
])

print(f"\nLLM Answer: {response['message']['content']}")
