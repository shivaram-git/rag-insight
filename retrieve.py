
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)

# Load existing FAISS database
vectorstore = FAISS.load_local(
    "faiss_db",
    embeddings,
    allow_dangerous_deserialization=True
)

# Ask a question
question = input("Ask your question: ")

# Retrieve the 3 most relevant chunks
results = vectorstore.similarity_search(
    question,
    k=3
)

# Display retrieved information
print("\nRelevant information:\n")

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}")
    print(doc.page_content)
    print("Source:", doc.metadata.get("source", "Unknown"))
