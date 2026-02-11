#!/usr/bin/env python3
"""
CPWD Manual GPT - RAG-based Chatbot
Answers questions about CPWD Works Manual 2024 (91 pages)
"""

import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community import vectorstores
from langchain_core.stores import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.memory.buffer_window import ConversationBufferWindowMemory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.docstore.document import Document
import streamlit as st

# ============================================================
# CONFIGURATION
# ============================================================

# File paths
PDF_FILE = "CPWD_Works_Manual_2024.pdf"
VECTORSTORE_DIR = "VectorStore"

# HuggingFace
HF_TOKEN = os.getenv("HUGGING_FACE_HUB_TOKEN")
if not HF_TOKEN:
    raise ValueError("❌ Please set HUGGING_FACE_HUB_TOKEN environment variable. Get a token from https://huggingface.co/settings/tokens")
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-dot-v1"

# Text Splitting
CHILD_CHUNK_SIZE = 50
CHILD_CHUNK_OVERLAP = 0
PARENT_CHUNK_SIZE = 2000
PARENT_CHUNK_OVERLAP = 100
CHILD_SEPARATORS = ['\n']
PARENT_SEPARATORS = ['####', '##', '#']

# Retrieval
BM25_TOP_K = 2
ENSEMBLE_WEIGHTS = [0.5, 0.5]  # [FAISS, BM25]
CONTEXT_DOCS_LIMIT = 3

# LLM Generation
MAX_NEW_TOKENS = 1000
TEMPERATURE = 0.1
TOP_P = 0.8
TOP_K = 40

# Memory
CONVERSATION_WINDOW = 1  # Keep last N exchanges

print("✅ Configuration loaded")

# ============================================================
# LOAD DOCUMENTS
# ============================================================

@st.cache_resource
def load_documents():
    """Load PDF with automatic page splitting"""
    if not os.path.exists(PDF_FILE):
        raise FileNotFoundError(f"❌ PDF file not found: {PDF_FILE}")

    print(f"📄 Loading PDF: {PDF_FILE} (91 pages, 18.2 MB)")
    loader = PyPDFLoader(PDF_FILE)
    docs = loader.load()
    print(f"✅ Loaded {len(docs)} pages from PDF")
    return docs

# ============================================================
# RETRIEVER
# ============================================================

@st.cache_resource
def create_retriever(_documents):
    """
    Create an ensemble retriever combining semantic (FAISS) and keyword (BM25) search.

    Uses parent-child document splitting:
    - Child chunks (50 chars): Used for embeddings
    - Parent chunks (2000 chars): Retrieved as context

    Args:
        _documents: List of Document objects to index

    Returns:
        EnsembleRetriever: Hybrid retriever with 50/50 weighting
    """
    try:
        # 1. Pick device automatically
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔧 Using device: {device}")

        embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device}
        )

        # 2. Load or build the FAISS vectorstore
        if os.path.isdir(VECTORSTORE_DIR):
            print("> LOADING EXISTING VECTORSTORE…")
            vectorstore = vectorstores.FAISS.load_local(
                VECTORSTORE_DIR,
                embeddings=embedding_model,
                allow_dangerous_deserialization=True
            )
        else:
            print("> BUILDING NEW VECTORSTORE…")
            vectorstore = vectorstores.FAISS.from_documents(
                documents=_documents,
                embedding=embedding_model
            )
            vectorstore.save_local(VECTORSTORE_DIR)

        # 3. Set up splitters
        child_splitter = RecursiveCharacterTextSplitter(
            separators=CHILD_SEPARATORS,
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
            length_function=len
        )
        parent_splitter = RecursiveCharacterTextSplitter(
            separators=PARENT_SEPARATORS,
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
            length_function=len
        )

        # 4. Parent retriever (always add docs)
        parent_retriever = ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=InMemoryStore(),
            child_splitter=child_splitter,
            parent_splitter=parent_splitter
        )
        parent_retriever.add_documents(documents=_documents)

        # 5. Keyword retriever over the parent chunks
        chunks = parent_splitter.split_documents(_documents)
        keyword_retriever = BM25Retriever.from_documents(chunks)
        keyword_retriever.k = BM25_TOP_K

        print("> RETRIEVER READY (device:", device, ")")
        return EnsembleRetriever(
            retrievers=[parent_retriever, keyword_retriever],
            weights=ENSEMBLE_WEIGHTS
        )

    except Exception as e:
        print(f"❌ Error creating retriever: {e}")
        raise

# ============================================================
# LLM
# ============================================================

@st.cache_resource
def create_llm():
    """Initialize HuggingFace Inference Client"""
    if not HF_TOKEN or HF_TOKEN.strip() == "":
        raise ValueError("❌ HuggingFace token is missing! Get one from https://huggingface.co/settings/tokens")

    print("🔄 Connecting to HuggingFace Inference API...")

    client = InferenceClient(
        model=MODEL_NAME,
        token=HF_TOKEN,
    )

    print("✅ Connected to HuggingFace endpoint!")
    return client

# ============================================================
# MEMORY & QUERY FUNCTION
# ============================================================

def create_memory():
    """Initialize conversation memory"""
    return ConversationBufferWindowMemory(k=CONVERSATION_WINDOW, return_messages=True)

def query_with_memory(query: str, retriever, memory):
    """Query with conversation memory augmentation"""
    messages = memory.chat_memory.messages
    user_messages = [msg for msg in messages if isinstance(msg, HumanMessage)]

    if user_messages:
        last_user_message = user_messages[-1].content
        combined_query = f"{last_user_message}, {query}"
    else:
        combined_query = query

    docs = retriever.invoke(combined_query)
    return docs

# ============================================================
# PROMPT TEMPLATE
# ============================================================

template = """
You are a chatbot tasked with answering user questions.
You are provided with context about the CPWD Manual 2024, which offers updated project guidelines.

If the context contains any Markdown tables (i.e. lines beginning **and** ending with `|`, plus a header row of `---` under the headers), copy those tables **verbatim**—including all pipes, hyphens, and alignment—and wrap them in a fenced code block labeled `markdown` so they render correctly. For example:

```markdown
| Description | A (%) | B (%) |
|-------------|-------|-------|
| DC          | 2.0   | 3.0   |
```

<context>
{context}
</context>

Chat history:
{chat_history}

⚠️ **Do NOT re-answer or repeat any previous questions in the chat history. Only answer the final user question.** ⚠️
Answer concisely using only the context and chat history.
If you don't know the answer, reply exactly:
"I am sorry, I don't have an answer to your query. Please ask your question in another words".

User: {input}
Assistant: """

prompt = PromptTemplate(template=template, input_variables=["context", "chat_history", "input"])

# ============================================================
# STREAMLIT UI
# ============================================================

def main():
    # Page config
    st.set_page_config(page_title="CPWD Manual GPT", page_icon="📚")
    st.title("📚 CPWD MANUAL GPT")
    st.caption("Ask questions about CPWD Works Manual 2024 (91 pages)")

    # Load resources
    documents = load_documents()
    retriever = create_retriever(documents)
    llm = create_llm()

    # Initialize memory in session state
    if "memory" not in st.session_state:
        st.session_state.memory = create_memory()

    memory = st.session_state.memory

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Clear chat button in sidebar
    with st.sidebar:
        st.header("Options")
        st.write(f"📄 **Document**: {PDF_FILE}")
        st.write(f"🤖 **Model**: {MODEL_NAME}")
        st.write(f"📊 **Pages Loaded**: {len(documents)}")

        if st.button("🔄 Clear Chat"):
            st.session_state.messages = []
            st.session_state.memory = create_memory()
            st.rerun()

    # Chat input
    if user_query := st.chat_input("Ask about CPWD Manual..."):
        # Validate input
        if not user_query or user_query.strip() == "":
            st.warning("Please enter a question")
            st.stop()

        # Truncate very long queries
        if len(user_query) > 1000:
            user_query = user_query[:1000]
            st.warning("⚠️ Query truncated to 1000 characters")

        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Process query
        try:
            # Add to memory
            memory.chat_memory.add_user_message(user_query)

            # Retrieve documents
            docs = query_with_memory(user_query, retriever, memory)[:CONTEXT_DOCS_LIMIT]

            if not docs or len(docs) == 0:
                response = "I couldn't find relevant information in the CPWD Manual. Please try rephrasing your question."
            else:
                # Build context
                context = "\n\n".join(doc.page_content for doc in docs)

                # Get chat history
                mem_vars = memory.load_memory_variables({})
                chat_hist = mem_vars.get("chat_history", "")

                # Format prompt using the PromptTemplate
                filled = prompt.format(
                    context=context,
                    chat_history=chat_hist,
                    input=user_query
                )

                # Generate response
                with st.spinner("Thinking..."):
                    result = llm.chat_completion(
                        messages=[{"role": "user", "content": filled}],
                        max_tokens=MAX_NEW_TOKENS,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                    )
                    response = result.choices[0].message.content

                # Clean response (remove any continuation after "\nUser:")
                response = response.split("\nUser:")[0].strip()

                # Add to memory
                memory.chat_memory.add_ai_message(response)

        except Exception as e:
            response = f"⚠️ An error occurred: {str(e)}"

        # Display assistant response
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

if __name__ == "__main__":
    main()
