# CPWD Manual GPT Chatbot

RAG-based conversational AI for answering questions about the CPWD Works Manual 2024 (91-page government manual).

## ✨ Features

- 🤖 **Hybrid Retrieval**: Combines semantic search (FAISS) with keyword search (BM25)
- 🧠 **Smart Chunking**: Parent-child document splitting for better context
- 💬 **Conversation Memory**: Maintains context across exchanges
- 📊 **Table Support**: Preserves markdown table formatting (DC charges, technical sanctions)
- 🌐 **Professional UI**: Streamlit chat interface with sidebar controls
- ⚡ **Cloud-powered**: Uses HuggingFace Inference API (no local model download!)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

The application requires a HuggingFace API token to access the Llama model.

**Create a `.env` file:**
```bash
cp .env.example .env
```

**Add your HuggingFace token to `.env`:**
```
HUGGING_FACE_HUB_TOKEN=your_actual_token_here
```

**Get a HuggingFace token:**
1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is sufficient)
3. Copy and paste it into your `.env` file

**Load environment variables before running:**
```bash
export $(cat .env | xargs)
```

Or use a package like `python-dotenv` (already in requirements.txt) which loads `.env` automatically.

### 3. Prepare Data

Ensure `CPWD_Works_Manual_2024.pdf` is in the project directory (91 pages, 18.2 MB).

### 4. Run the Application

**Convert notebook to Python script:**
```bash
jupyter nbconvert --to script CPWD_CHAT.ipynb
```

**Launch Streamlit app:**
```bash
streamlit run CPWD_CHAT.py
```

The Streamlit interface will open automatically in your browser at `http://localhost:8501`

## 💻 System Requirements

- **Python**: 3.8+
- **RAM**: 4GB minimum
- **GPU**: Not required (using HuggingFace Inference API)
- **Internet**: Required for HF API calls
- **HuggingFace Token**: Required (see Environment Setup above)

## 🏗️ Architecture

### Hybrid Retrieval Pipeline

```
PDF (91 pages)
    ↓
PyPDFLoader (page-level splitting)
    ↓
Text Chunking (Parent-Child)
    ├── Child chunks (50 chars) → FAISS embeddings
    └── Parent chunks (2000 chars) → Retrieved context
    ↓
Ensemble Retriever (50/50 weighting)
    ├── FAISS (semantic search)
    └── BM25 (keyword search)
    ↓
Llama-3.2-3B-Instruct (via HF Inference API)
    ↓
Streamlit Chat Interface
```

### Key Components

1. **Document Loading**: PyPDFLoader splits PDF into 91 page-level documents
2. **Embeddings**: sentence-transformers/multi-qa-MiniLM-L6-dot-v1
3. **Vector Store**: FAISS (persisted locally after first run)
4. **Retrieval**: Ensemble of FAISS + BM25 (3 documents per query)
5. **LLM**: meta-llama/Llama-3.2-3B-Instruct via HuggingFace endpoint
6. **Memory**: ConversationBufferWindowMemory (keeps last exchange)

### Configuration

All parameters are configurable in Cell 3 (Configuration section):

```python
# Text Splitting
CHILD_CHUNK_SIZE = 50
PARENT_CHUNK_SIZE = 2000

# Retrieval
BM25_TOP_K = 2
ENSEMBLE_WEIGHTS = [0.5, 0.5]
CONTEXT_DOCS_LIMIT = 3

# LLM Generation
MAX_NEW_TOKENS = 1000
TEMPERATURE = 0.1
```

## 📖 Sample Queries

Try these questions (based on actual PDF content):

1. **DC Charges Query**:
   "What are the DC charges for construction works costing below Rs. 100 crore?"
   → Should return: **5.5%** (from page 18 table)

2. **Technical Query**:
   "What are the pre-construction activities for normal works?"
   → Returns section 3.1.1 content

3. **Conversation Memory**:
   - First: "What is reconciliation of accounts?"
   - Follow-up: "What is the procedure for it?"
   → Uses context from previous question

## 🛠️ Troubleshooting

### HuggingFace API Errors
- **Issue**: "Token is invalid" or "Please set HUGGING_FACE_HUB_TOKEN"
- **Solution**:
  - Verify your `.env` file contains a valid HuggingFace token
  - Ensure environment variables are loaded: `export $(cat .env | xargs)`
  - Get a new token from https://huggingface.co/settings/tokens if needed

### PDF Not Found
- **Issue**: "PDF file not found"
- **Solution**: Ensure `CPWD_Works_Manual_2024.pdf` is in the same directory

### Slow Responses
- **Issue**: API takes 5-10 seconds per response
- **Solution**: This is normal for HuggingFace free tier; consider upgrading for faster inference

### VectorStore Build Fails
- **Issue**: "Error creating retriever"
- **Solution**: Delete `VectorStore/` directory and re-run Cell 5

### Streamlit Port Already in Use
- **Issue**: "Address already in use"
- **Solution**: Run `streamlit run CPWD_CHAT.py --server.port 8502`

## 📂 Project Structure

```
.
├── CPWD_CHAT.ipynb              # Main Jupyter notebook
├── CPWD_CHAT.py                 # Converted Python script (for Streamlit)
├── CPWD_Works_Manual_2024.pdf   # Source document (91 pages)
├── VectorStore/                 # FAISS index (auto-generated, gitignored)
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── .env                         # Your environment variables (create this, gitignored)
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## ⏱️ Performance

- **First Run**: 3-5 minutes (vectorstore creation from 91 pages)
- **Subsequent Runs**: ~30 seconds (loads existing vectorstore)
- **Query Response Time**: 3-8 seconds (HuggingFace API)
- **Memory Usage**: ~2-3 GB RAM

## 🎯 For Interview Demo

### Preparation Checklist
- [ ] Run notebook cells 0-9 sequentially
- [ ] Verify vectorstore builds successfully (Cell 5)
- [ ] Convert to Python script
- [ ] Launch Streamlit app
- [ ] Test 2-3 sample queries
- [ ] Prepare to explain hybrid retrieval approach

### Demo Script
1. **Show UI** (30 sec): Clean Streamlit interface, sidebar with document info
2. **Simple Query** (30 sec): "What is CPWD?" → Show quick response
3. **Table Query** (60 sec): DC charges query → Show table preservation
4. **Memory Demo** (60 sec): Multi-turn conversation about same topic
5. **Code Walkthrough** (2 min): Show configuration, hybrid retrieval, endpoint setup
6. **Architecture Explanation** (2 min): PDF → Chunking → Retrieval → LLM

### Key Talking Points
- **No model download**: Uses HuggingFace Inference API (works anywhere!)
- **Hybrid retrieval**: Combines semantic understanding + exact keyword matching
- **Smart chunking**: Small embeddings, large context windows
- **Professional UI**: Streamlit provides clean, production-ready interface
- **Table handling**: Special prompt engineering preserves table formatting

## 📝 License

For educational and demonstration purposes.

## 🙏 Acknowledgments

- **CPWD**: Central Public Works Department for the manual
- **LangChain**: RAG framework
- **HuggingFace**: Model hosting and inference API
- **Streamlit**: UI framework
