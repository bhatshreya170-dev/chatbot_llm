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

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="gemma:2b") 
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

def process_and_query(file_path, question):
  
  # 1. Load and Split Document
  if file_path.lower().endswith(".pdf"):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
  elif file_path.lower().endswith(".txt"):
    with open(file_path, "r", encoding="utf-8") as f:
      docs = [Document(page_content=f.read())]
  else:
    raise ValueError("Unsupported file type. Please provide a .pdf or .txt file.")

  splits = text_splitter.split_documents(docs)

  # 2. Create Vector Store and Retriever
  vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
  retriever = vectorstore.as_retriever()

  # 3. Create RAG Chain
  template = """Answer the question based only on the following context:
  {context}
  Question: {question}
  """
  prompt = ChatPromptTemplate.from_template(template)
  rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
  )

  # 4. Invoke Chain and get Answer
  answer = rag_chain.invoke(question)
  return answer

@app.route('/')
def index():
  return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
  # Use .get() for safer access to form data
  file = request.files.get('file')
  question = request.form.get('question')

  if not file or not file.filename or not question:
    return jsonify({"error": "File and question are required."}), 400

  tmp_path = None
  try:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
      file.save(tmp.name)
      tmp_path = tmp.name
    answer = process_and_query(tmp_path, question)
    return jsonify({"answer": answer})
  except Exception as e:
    print(f"An error occurred: {e}")
    return jsonify({"error": "An error occurred while processing your request."}), 500
  finally:
    if tmp_path and os.path.exists(tmp_path):
      os.remove(tmp_path)

if __name__ == "__main__":
  app.run(debug=True, port=5000)