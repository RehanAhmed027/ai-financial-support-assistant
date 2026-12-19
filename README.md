# AI Financial Support Assistant using RAG and Agentic AI

A Streamlit application that answers debt and credit education questions from the supplied PDFs and routes arithmetic/DTI questions to a calculator tool.

## Features

- PDF ingestion and page-level source metadata
- Chunking with overlap
- Local sentence-transformer embeddings
- Chroma vector database
- Similarity retrieval (top 5 chunks)
- LLM answer generation grounded in retrieved excerpts
- Simple agent router with two tools: financial document search and calculator
- Safe arithmetic parser (does not use Python `eval`)
- Streamlit chat UI and source display

## Project structure

```text
financial_support_assistant/
├── app.py
├── agent.py
├── rag_pipeline.py
├── requirements.txt
├── .env.example
├── README.md
├── data/
│   ├── your-money-goals-debt-booklet.pdf
│   └── want-credit-to-work-for-you.pdf   # add this second assignment PDF
└── chroma_db/                            # generated at runtime
```

## 1. Prerequisites

- Python 3.10–3.12 recommended for best compatibility with the ML dependencies.
- An OpenAI API key for answer generation.
- The two PDF documents listed in the assignment.

## 2. Windows setup (PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

In `.env`, replace `your_openai_api_key_here` with your own API key. Never share or commit `.env`.

If `py -3.11` is unavailable, install Python 3.11 first. Python 3.13/3.14 may have compatibility issues with some ML packages.

## 3. Add the second PDF

The provided debt booklet is already in `data/`. Add the assignment's second PDF, **“CFPB – Want Credit to Work for You?”**, to the same folder. The app indexes every `.pdf` file in `data/`.

## 4. Run the app

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open it in your browser.

On first run, the app loads the PDFs, splits them into chunks, downloads the embedding model if needed, and creates the Chroma database. This may take several minutes. Use **Build / refresh knowledge base** after changing PDFs.

## 5. Example questions

Document search:
- How can I organize my debts?
- What should I do if I find an error in my credit report?
- What are the two debt repayment strategies discussed in the debt booklet?
- How can I check my credit report?

Calculator:
- My monthly income is $5,000 and my monthly debt payments are $1,500. Calculate my debt-to-income ratio.
- Calculate 1500 / 5000 * 100.

Expected DTI example: 1,500 / 5,000 × 100 = 30%.

## Architecture

```text
User question
    |
    v
Agent router
    |----------------------------|
    v                            v
Financial document search      Calculator tool
    |                            |
    v                            v
PDFs -> chunks -> embeddings   Safe arithmetic parser
    |                            |
    v                            |
Chroma vector database           |
    |                            |
Retrieved passages                |
    |----------------------------|
                 |
                 v
          Final response
```

## How the RAG pipeline works

1. `PyPDFLoader` extracts text and page metadata from PDFs.
2. `RecursiveCharacterTextSplitter` creates chunks of 900 characters with 150-character overlap.
3. `sentence-transformers/all-MiniLM-L6-v2` converts chunks and queries to embeddings.
4. Chroma stores and retrieves the most relevant chunks.
5. `ChatOpenAI` generates an answer using retrieved context and instructions not to invent unsupported facts.
6. Source filename and page are shown for transparency.

## Agent routing

This is a lightweight rule-based agent/router, not a fully autonomous planning agent. It routes clear calculation/DTI questions to `calculate()` and other questions to `search_financial_documents` via `retrieve_context()`. This satisfies the assignment's basic two-tool requirement while keeping behavior easy to explain.

## Important notes / limitations

- The second credit PDF is not included in this starter bundle because it was not among the uploaded files. Add it to `data/` before testing credit-report questions.
- The application is educational and should not be used as professional financial advice.
- The document search uses semantic similarity, not hybrid keyword + vector retrieval or reranking; these are optional enhancements unless your instructor specifies otherwise.
- API usage may incur charges. Embedding runs locally, but the chat model uses the OpenAI API.
- Do not enter personal account numbers, Social Security numbers, passwords, or other sensitive information.

## Troubleshooting

**`OPENAI_API_KEY is missing`**: Check that `.env` exists and contains your key, with no surrounding quotes required.

**No PDFs found**: Confirm the PDF files are inside `data/`.

**Dependency install errors**: Use Python 3.11 in a fresh virtual environment and reinstall `requirements.txt`.

**Bad answers / missing citations**: Rebuild the knowledge base and verify the relevant text exists in the PDFs. The app shows retrieved source pages, but always verify important financial information in the original documents.
