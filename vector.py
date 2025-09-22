"""
Vector Store Setup
- Reads CSV reviews
- Applies light chunking
- Builds or loads a local ChromaDB
- Exposes a retriever
"""

import os
from re import search

import pandas as pd
from dotenv import load_dotenv
from typing import List
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.testing.suite.test_reflection import metadata

#### CONFIG ####
load_dotenv()

DATA_PATH = os.getenv("DATA_PATH", "./data/realistic_restaurant_reviews.csv")
DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "restaurant_reviews")

#### EMBEDDINGS ####
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

#### LOAD DATA ####
df = pd.read_csv(DATA_PATH)

#### SPLITTER ####
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=["\n\n", "\n", " ", ""]
)

#### VECTOR STORE ####
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=DB_DIR,
    embedding_function=embeddings,
)

def build_documents() -> List[Document]:
    docs: List[Document] = []
    for index, row in df.iterrows():
        title = str(row.get("Title", "")).strip()
        review = str(row.get("Review", "")).strip()
        rating = row.get("Rating", None)
        date = str(row.get("Date", "")).strip()

        base_text = (title + " " + review).strip()
        if not base_text:
            continue

        chunks = splitter.split_text(base_text)
        for chunk_index, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "title": title or f"Review {index}",
                    "rating": rating,
                    "date": date,
                    "row_id": int(index),
                    "chunk_index": chunk_index,
                }
            ))

    return docs

existing = vector_store.get(include=[])

if len(existing.get("ids", [])) == 0:
    documents = build_documents()
    ids = [f"{doc.metadata['row_id']}-{doc.metadata["chunk_index"]}" for doc in documents]
    vector_store.add_documents(documents=documents, ids=ids)

#### RETRIEVER ####
retriever = vector_store.as_retriever(
    search_type="mmr",
    seach_kwargs={
        "k": 5,
        "fetch_k": 25,
        "lambda_mult": 0.8,
    }
)

def format_documents_for_prompt(docs: List[Document]) -> str:
    """
    Produces a compact, readable context block for the LLM.
    """
    lines: List[str] = []
    for index, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        title = metadata.get("title", "Untitled")
        rating = metadata.get("rating", "N/A")
        date = metadata.get("date", "N/A")
        snippet = doc.page_content.strip().replace("\n", " ")

        if len(snippet) > 400:
            snippet = snippet[:400] + "..."
        lines.append(f"{index} | {title} | Rating: {rating} | Date: {snippet}")

    return "\n\n".join(lines)