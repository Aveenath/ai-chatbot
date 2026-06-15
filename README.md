# AI Customer Support Chatbot

An AI-powered customer support chatbot built with RAG (Retrieval Augmented Generation). 
Upload any company FAQ PDF and ask questions — the chatbot answers based on the document.

## Live Demo
- Frontend: https://aveenath-ai-chatbot.netlify.app
- Backend API: https://ai-chatbot-production-8c26.up.railway.app

## Features
- Upload any PDF document
- Ask questions in natural language
- AI answers based on document content only
- Clean WhatsApp-style chat interface

## Tech Stack
- **Backend:** Python, FastAPI
- **AI:** Google Gemini 1.5 Flash
- **Vector Database:** ChromaDB
- **RAG Pipeline:** LangChain
- **Frontend:** HTML, CSS, JavaScript

## Algorithms Used

### 1. Text Chunking — RecursiveCharacterTextSplitter
Splits the uploaded PDF into small overlapping chunks of 500 characters with 50 character overlap. The overlap ensures context is not lost at chunk boundaries.

### 2. Embedding — all-MiniLM-L6-v2 (via ChromaDB)
Each text chunk is converted into a vector (list of numbers) that represents its meaning. This is done using a Transformer-based neural network called all-MiniLM-L6-v2, which runs automatically inside ChromaDB.

### 3. Similarity Search — Cosine Similarity / KNN
When a user asks a question, the question is also converted into a vector. ChromaDB then compares it with all stored chunk vectors using Cosine Similarity to find the 3 most semantically relevant chunks.

### 4. Answer Generation — Gemini 1.5 Flash (LLM)
The 3 most relevant chunks are combined with the user's question into a prompt. Google Gemini reads the prompt and generates a natural language answer based only on the provided context.
## How It Works
1. User uploads a company FAQ PDF
2. PDF is split into chunks and stored in ChromaDB
3. User asks a question
4. ChromaDB finds the most relevant chunks using cosine similarity
5. Gemini AI reads the chunks and generates an answer

## How To Run Locally
1. Clone the repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `venv\Scripts\activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Create `.env` file with your `GEMINI_API_KEY`
6. Run: `uvicorn main:app --reload`
7. Open `index.html` with Live Server

## Author
Aveenath — Computer Science Student