print("--- Script Started ---")

import os
from flask import Flask, request, jsonify, render_template
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaEmbeddings, OllamaLLM
import tempfile

app = Flask(__name__)

# === Initialize models once ===
app.logger.info("Loading embedding and LLM models...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="gemma:2b")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
app.logger.info("Models loaded.\n")

# === Core logic ===
def process_and_query(file_path, question):
    app.logger.info(f"Processing file: {file_path}")

    # 1. Load and Split Document
    if file_path.lower().endswith(".pdf"):
        app.logger.info("Detected PDF. Using PyPDFLoader...")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        app.logger.info(f"Loaded {len(docs)} pages.")
    elif file_path.lower().endswith(".txt"):
        app.logger.info("Detected TXT file. Reading content...")
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        docs = [Document(page_content=text)]
        app.logger.info(f"Loaded TXT with {len(text)} characters.")
    else:
        raise ValueError("Unsupported file type.")

    app.logger.info("Splitting document into chunks...")
    splits = text_splitter.split_documents(docs)
