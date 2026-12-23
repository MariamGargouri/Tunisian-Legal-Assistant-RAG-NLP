# 🇹🇳 Tunisian Legal RAG – نوّرني

**An AI-powered legal assistant that understands Tunisian Arabic dialect and answers questions about the Tunisian Personal Status Code (مجلة الأحوال الشخصية).**

## 📌 Overview

Tunisian Legal RAG is a conversational legal assistant designed to make Tunisian family law more accessible.

It allows users to ask legal questions using Tunisian Arabic, Arabizi (Tunisian Arabic written with Latin characters and numbers), or mixed Arabic/French.

The system retrieves relevant legal articles from the Tunisian Personal Status Code and uses a Large Language Model (LLM) to generate contextual answers supported by legal references.

## ✨ Key Features

- **Tunisian Dialect Understanding:** Handles Tunisian Arabic, Arabizi, and mixed-language queries.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant articles before generating an answer.
- **Hybrid Retrieval:** Combines semantic search using multilingual E5 embeddings with BM25 keyword search.
- **Legal References:** Provides answers with references to the retrieved legal articles.
- **Intelligent Query Reformulation:** Reformulates queries when the initial search results are weak.
- **Conversational Memory:** Maintains conversation context to handle follow-up questions.
- **Voice Input:** Supports voice interaction through speech-to-text transcription using Whisper.
- **Conditional Agent Workflow:** Uses LangGraph to manage the conversation and retrieval process.
- **Out-of-Scope Detection:** Identifies questions outside the scope of the Personal Status Code.

## 🏗️ Architecture

The application follows a RAG-based architecture with a conditional agent workflow.

### Main workflow

1. **Question Understanding:** Identifies the user's language, intent, and legal topic.
2. **Scope Detection:** Checks whether the question concerns the Tunisian Personal Status Code.
3. **Information Retrieval:** Searches for relevant legal articles using semantic and keyword-based retrieval.
4. **Query Reformulation:** Improves the search query when the initial results are insufficient.
5. **Answer Generation:** Uses Gemini to generate a contextual answer based on retrieved legal articles.
6. **Citation Validation:** Checks that cited articles correspond to the retrieved legal content.
7. **Conversational Memory:** Stores the interaction to support follow-up questions.

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| RAG | Retrieval-Augmented Generation |
| Embeddings | Multilingual E5 |
| Retrieval | Semantic Search, BM25 |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain |
| Speech Recognition | Whisper |
| Web Interface | Gradio |

## 📂 Project Structure

```text
Tunisian-Legal-RAG/
│
├── app.py
├── agent_graph.py
├── llm.py
├── memoire.py
├── normalize.py
├── rag.py
├── retrieval.py
├── stt.py
│
├── data/
│   ├── articles.json
│   ├── articles_indexes.json
│   └── embeddings.npy
│
├── build_index.py
├── get_majalla.py
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/Tunisian-Legal-RAG.git
cd Tunisian-Legal-RAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file based on `.env.example`:

```bash
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_model_name
GEMINI_MODEL_REPONSE=your_response_model
WHISPER_SIZE=large-v3-turbo
STT_PROMPT=1
STT_MOTEUR=whisper
```

Add your Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Prepare the legal document index

If the required data files are not already provided:

```bash
python get_majalla.py
python build_index.py
```

## 🚀 Run the Application

Launch the Gradio interface:

```bash
python app.py
```

Open your browser at:

```text
http://127.0.0.1:7860
```

## ⚖️ Disclaimer

This project is an educational and informational tool. Its responses are generated using retrieved legal documents and AI models. It does not replace professional legal advice or consultation with a qualified lawyer.

---

**Built with Python, RAG, LangGraph and Google Gemini.**
