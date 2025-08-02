from typing import List
import os
from utils import get_embedding_function, create_chroma_vector_store, load_documents_from_folder, chunk_documents
from langchain.schema import Document

# Define the directory containing the input files and the supported file types
input_files_dir: str = "files"
supported_file_types: List[str] = [".pdf"]

# Load the PDF document using utility function (removes redundant file listing)
documents: List[Document] = load_documents_from_folder(input_files_dir, supported_file_types)
print(f"Number of documents loaded: {len(documents)}")

# Initialize the HuggingFace embeddings using utility function
embeddings = get_embedding_function("all-MiniLM-L6-v2")
print("Embeddings initialized")

# Split the documents into chunks using utility function
texts: List[Document] = chunk_documents(documents, embeddings)
print(f"Number of text chunks: {len(texts)}")

# Create the Chroma vector store using utility function
create_chroma_vector_store(texts, embeddings, persist_directory="chroma_db")
print("Chroma vector store created")