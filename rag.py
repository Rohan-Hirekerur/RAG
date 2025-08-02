from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import datetime
import humanize
import streamlit as st
import logging
from utils import get_embedding_function, create_chroma_vector_store, load_chroma_vector_store
import os


# Helper function to check if Chroma DB exists and is up-to-date
def is_chroma_db_initialized(persist_directory="chroma_db"):
    # Check if the Chroma DB directory exists and is not empty
    return os.path.exists(persist_directory) and any(os.scandir(persist_directory))


# Streamlit status panel (list of logs)
if "log_messages" not in st.session_state:
    st.session_state["log_messages"] = []
status_panel = st.sidebar.container()


def log_and_status(message, level="info"):
    # Add log message to session state
    st.session_state["log_messages"].append((level, message))
    # Show only the latest log in real time
    status_panel.markdown(f"- **[{level.upper()}]** {message}")


# Initialize the HuggingFace embeddings using utility function (only if not already in session state)
if "embedding_function" not in st.session_state:
    log_and_status("Initializing HuggingFace embeddings...")
    st.session_state["embedding_function"] = get_embedding_function("all-MiniLM-L6-v2")
    log_and_status("Embeddings initialized.")
embedding_function = st.session_state["embedding_function"]

# Initialize Chroma vector store only if not already in session state or if DB is missing
if ("db" not in st.session_state) or (not is_chroma_db_initialized("chroma_db")):
    log_and_status("Loading existing Chroma vector store from disk...")
    st.session_state["db"] = load_chroma_vector_store(embedding_function, persist_directory="chroma_db")
    log_and_status("Chroma vector store loaded.")
db = st.session_state["db"]

# Initialize retriever only if not already in session_state
if "retriever" not in st.session_state:
    log_and_status("Creating retriever...")
    st.session_state["retriever"] = db.as_retriever()
    log_and_status("Retriever created.")
retriever = st.session_state["retriever"]

# Initialize QA chain only if not already in session state
if "qa" not in st.session_state:
    log_and_status("Creating QA chain...")
    st.session_state["qa"] = RetrievalQA.from_chain_type(
        llm=Ollama(model="llama3.2:1b"),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    log_and_status("QA chain created.")
qa = st.session_state["qa"]

# Get the current date and time
now = datetime.datetime.now()

# Format the date and time
date = now.strftime("%Y-%m-%d")
timestamp = now.strftime("%H:%M:%S")

# Humanize the timestamp
humanized_time = humanize.naturaltime(now)

# Streamlit UI
st.title("RAG QA Chatbot")
st.write(f"Conversation on {date} at {timestamp} ({humanized_time})")
if "conversation" not in st.session_state:
    st.session_state["conversation"] = []
# Streamlit UI improvements: use a form for input and submit
with st.form(key="qa_form"):
    query = st.text_input("Enter your question:")
    submit = st.form_submit_button("Ask")
if submit and query:
    log_and_status(f"Received query: {query}")
    # Use a more specific and detailed prompt for RAG
    prompt = f"Answer the following question based on the retrieved documents: {query}. Provide a concise and accurate response in markdown format, and include any relevant context from the sources."
    log_and_status("Invoking QA chain...")
    try:
        result = qa.invoke(prompt)
        log_and_status("Response generated.")
        # Display answer only once
        st.markdown(f"{query}")
        st.markdown(f"{result['result'].strip() if result['result'].strip() else 'No answer generated.'}")
        st.markdown("---")
        st.markdown("**References:**")
        for i, doc in enumerate(result["source_documents"], 1):
            title = doc.metadata.get('title', 'Unknown Title')
            author = doc.metadata.get('author', 'Unknown Author')
            year = doc.metadata.get('year', 'Unknown Year')
            source = doc.metadata.get('source', 'Unknown Source')
            page = doc.metadata.get('page', 'Unknown Page')
            total_pages = doc.metadata.get('total_pages', 'Unknown Total Pages')
            ref_str = f"[{i}] **{title}**. {author}. ({year}). *{source}*, pp. {page}/{total_pages}."
            st.markdown(ref_str)
            st.markdown(f"> {doc.page_content.replace('\n', ' ')}")
            st.markdown("---")
            log_and_status(ref_str, level="info")
            log_and_status(f"> {doc.page_content.replace('\n', ' ')}", level="info")
            log_and_status("---", level="info")
        log_and_status("References displayed.")
        log_and_status("Conversation logged to console.")
    except Exception as e:
        log_and_status(f"Error during QA invocation: {e}", level="error")
        st.error(f"An error occurred: {e}")
