import os
import hashlib
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_db"

COLLECTION_NAME = "financial_support_documents"

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180

TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))

PDF_FILES = [
    DATA_DIR / "bcfp_your-money-goals_debt_booklet_print.pdf",
    DATA_DIR / "cfpb_ymyg_want-credit-to-work-for-you_booklet_print.pdf",
]


def get_openai_client():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to your .env file."
        )

    return OpenAI()


def get_database():
    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


def split_text(text):
    text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            boundary = max(
                text.rfind(". ", start, end),
                text.rfind(" ", start, end)
            )

            if boundary > start + int(CHUNK_SIZE * 0.65):
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def load_pdf_chunks():
    missing = [
        str(pdf) for pdf in PDF_FILES
        if not pdf.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing PDF files: " + ", ".join(missing)
        )

    all_chunks = []

    for pdf_path in PDF_FILES:
        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            page_text = (page.extract_text() or "").strip()

            if not page_text:
                continue

            chunks = split_text(page_text)

            for chunk_number, chunk_text in enumerate(chunks):
                unique_text = (
                    f"{pdf_path.name}|{page_number}|"
                    f"{chunk_number}|{chunk_text}"
                )

                chunk_id = hashlib.sha256(
                    unique_text.encode("utf-8")
                ).hexdigest()[:24]

                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                        "chunk": chunk_number
                    }
                })

    if not all_chunks:
        raise RuntimeError(
            "No extractable text was found in the PDFs."
        )

    return all_chunks


def create_embeddings(texts, batch_size=64):
    client = get_openai_client()
    embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        embeddings.extend(
            item.embedding for item in response.data
        )

    return embeddings


def build_or_load_vectorstore(force_rebuild=False):
    client, collection = get_database()

    if collection.count() > 0 and not force_rebuild:
        return collection

    chunks = load_pdf_chunks()

    if force_rebuild and collection.count() > 0:
        client.delete_collection(COLLECTION_NAME)

        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    batch_size = 64

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        vectors = create_embeddings([
            item["text"] for item in batch
        ])

        collection.add(
            ids=[item["id"] for item in batch],
            documents=[item["text"] for item in batch],
            metadatas=[
                item["metadata"] for item in batch
            ],
            embeddings=vectors
        )

    return collection


def get_index_status():
    _, collection = get_database()

    return {
        "count": collection.count()
    }


def search_financial_documents(
    question,
    top_k=TOP_K
):
    """Tool 1: Search both CFPB PDFs using semantic retrieval."""

    collection = build_or_load_vectorstore()

    query_embedding = create_embeddings([question])[0]

    result_count = min(top_k, collection.count())

    if result_count == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=result_count,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved_documents = []

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        retrieved_documents.append({
            "text": document,
            "source": metadata.get("source", "Unknown PDF"),
            "page": metadata.get("page", "?"),
            "distance": distance
        })

    return retrieved_documents
