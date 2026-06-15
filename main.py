# FastAPI is the framework that runs our backend server
from fastapi import FastAPI, UploadFile, File

# Ollama lets our Python code talk to the AI running on our laptop
import ollama

# These help us read and work with files and folders
import os
import shutil

# LangChain tools to read PDFs and split them into chunks
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ChromaDB stores our document chunks so we can search them later
import chromadb

# Turn on our FastAPI server
app = FastAPI()

# Import CORS middleware — this allows our frontend (port 5500) 
# to talk to our backend (port 8000)
# Without this, the browser blocks the connection for security reasons
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Allow requests from any origin
    allow_methods=["*"],   # Allow GET, POST, etc.
    allow_headers=["*"],   # Allow all headers
)

# PersistentClient saves data to a folder called "chroma_db" on disk
# This means uploaded PDFs are remembered even after server restarts
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Create a "collection" inside ChromaDB — like a folder inside the filing cabinet
# This is where all our PDF chunks will be stored
collection = chroma_client.get_or_create_collection(name="documents")

# Create a folder called "uploads" to temporarily save PDF files
os.makedirs("uploads", exist_ok=True)


# ─── ROUTE 1: Homepage ────────────────────────────────────────────────────────
# Just to test our server is running
@app.get("/")
def home():
    return {"message": "AI Chatbot is alive!"}


# ─── ROUTE 2: Upload a PDF ────────────────────────────────────────────────────
# This route lets users upload a PDF file
# The chatbot will read it and store it so it can answer questions about it
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Save the uploaded PDF file to our "uploads" folder
    file_path = f"uploads/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Use PyPDFLoader to read the PDF and extract all the text from it
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split the text into smaller chunks of 500 characters
    # Why? Because AI works better with smaller focused pieces of text
    # overlap=50 means each chunk shares 50 characters with the next one
    # so we don't lose context at the edges
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # Save each chunk into ChromaDB with a unique ID
    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk.page_content],  # the actual text
            ids=[f"{file.filename}_{i}"]     # unique ID for each chunk
        )

    # Tell the user how many chunks were stored
    return {"message": f"Uploaded! Stored {len(chunks)} chunks from {file.filename}"}


# ─── ROUTE 3: Ask a question ──────────────────────────────────────────────────
# This is the main chatbot route
# User sends a question → we search the PDF → we ask Llama → we return the answer
@app.get("/ask")
def ask(question: str):

    # Step 1: Search ChromaDB for the most relevant chunks related to the question
    # n_results=3 means "give me the 3 most relevant chunks"
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    # Step 2: Join those chunks together into one block of context text
    context = "\n".join(results["documents"][0])

    # Step 3: Build a prompt that gives Llama both the context and the question
    # This is the RAG part — we're giving the AI the relevant info before asking
    prompt = f"""You are a helpful customer support assistant.
Use the following information to answer the question.
If the answer is not in the information provided, say "I don't have that information."

Information:
{context}

Question: {question}

Answer:"""

    # Step 4: Send the prompt to Llama running on our laptop via Ollama
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    # Step 5: Extract the text answer and return it as JSON
    answer = response["message"]["content"]
    return {"question": question, "answer": answer}