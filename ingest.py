
import json

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load website URLs
with open("knowledge/sources.json", "r", encoding="utf-8") as file:
    sources = json.load(file)


# Extract website content
documents = []

for source in sources:

    print("Loading:", source["name"])

    loader = UnstructuredURLLoader(
        urls=[source["url"]],
        strategy="fast"
    )

    docs = loader.load()

    for doc in docs:
        doc.metadata["source"] = source["name"]

    documents.extend(docs)


# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)


# Display results
print("\nTotal documents:", len(documents))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
if chunks:
    print(chunks[0].page_content)
    print(chunks[0].metadata)
