# RAG QA Chatbot

This project is a Retrieval-Augmented Generation (RAG) QA chatbot built with Streamlit, LangChain, ChromaDB, HuggingFace embeddings, and Ollama. It allows users to ask questions about PDF documents and get contextually relevant answers with references.

## Features
- Upload and index PDF documents for semantic search
- Uses HuggingFace embeddings for document chunking and vectorization
- Stores and retrieves document vectors using ChromaDB
- Answers questions using an LLM (Ollama)
- Displays references and source context for each answer
- Real-time logging in the Streamlit sidebar

## Folder Structure
```
conversation.md           # Conversation log (if used)
rag.py                    # Main Streamlit app
requirements.txt          # Python dependencies
utils.py                  # Utility functions for embeddings, vector store, etc.
vector_store_creator.py   # Script to create and persist the Chroma vector store
chroma_db/                # ChromaDB persistent storage
files/                    # Folder for PDF documents
```

## Setup Instructions
1. **Clone the repository**
   ```
   git clone <repo-url>
   cd RAG
   ```

2. **Install Python dependencies**
   Make sure you are using Python 3.12 or newer. Create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate   # On Windows
   pip install -r requirements.txt
   ```

3. **Add PDF documents**
   Place your PDF files in the `files/` directory. Example:
   ```
   files/Agentic AI_ Ethics and Applications_.pdf
   ```

4. **Create the Chroma vector store**
   Run the vector store creator script to index your documents:
   ```
   python vector_store_creator.py
   ```
   This will process the PDFs, chunk them, embed them, and persist the vector store in `chroma_db/`.

5. **Run the Streamlit app**
   ```
   streamlit run rag.py
   ```
   Open the provided local URL in your browser to interact with the chatbot.

## Usage
- Enter your question in the input box and submit.
- The chatbot will retrieve relevant document chunks and generate an answer using the LLM.
- References and source context are displayed for each answer.
- Real-time logs are shown in the sidebar for transparency and debugging.

## Requirements
See `requirements.txt` for all required Python packages and versions.

## Notes
- The project uses Ollama for LLM inference. Make sure Ollama is installed and running on your system.
- ChromaDB is used for fast vector search and persistence.
- HuggingFace embeddings are used for semantic chunking and retrieval.
- Only PDF files are supported for ingestion by default (can be extended).

## Troubleshooting
- If you encounter missing packages, run `pip install -r requirements.txt` again.
- For issues with Ollama, refer to [Ollama documentation](https://ollama.com/).
- For ChromaDB issues, see [Chroma documentation](https://docs.trychroma.com/).

## License
This project is provided for educational and research purposes. Please check individual package licenses for details.
