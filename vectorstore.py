
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from ingest import chunks


# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)


# Convert chunks into embeddings and store in FAISS
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)


# Save FAISS database locally
vectorstore.save_local("faiss_db")

print("Embeddings generated successfully!")
print("FAISS database saved!")
