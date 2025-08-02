import os
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain.schema import Document

def get_embedding_function(model_name: str = "all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)

def create_chroma_vector_store(documents: List[Document], embeddings, persist_directory: str = "chroma_db"):
    return Chroma.from_documents(documents, embeddings, persist_directory=persist_directory)

def load_documents_from_folder(folder: str, file_types: List[str] = [".pdf"]):
    file_paths = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and os.path.splitext(f)[1] in file_types
    ]
    documents = []
    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        documents.extend(loader.load())
    return documents

def chunk_documents(documents: List[Document], embeddings):
    text_splitter = SemanticChunker(embeddings)
    return text_splitter.split_documents(documents)

def load_chroma_vector_store(embeddings, persist_directory: str = "chroma_db"):
    """
    Loads an existing Chroma vector store from disk.
    """
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)