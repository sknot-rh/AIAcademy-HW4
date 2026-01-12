import os
import argparse
import whisper
import pdfplumber
import nltk
from nltk.tokenize import sent_tokenize
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- CONFIGURATION ---
BASE_URL = "http://localhost:1234/v1"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "rag_db"

# Initialize LM Studio LLM
local_llm = ChatOpenAI(
    base_url=BASE_URL,
    api_key="lm-studio",
    model="hugging-quants/Llama-3.2-1B-Instruct-Q8_0-GGUF",
    temperature=0.7
)

# Initialize LM Studio Embeddings
embeddings = OpenAIEmbeddings(
    base_url=BASE_URL,
    api_key="lm-studio",
    model="second-state/All-MiniLM-L6-v2-Embedding-GGUF",
    check_embedding_ctx_length=False
)

# Connect to Qdrant
client = QdrantClient(url=QDRANT_URL)


# --- STEP 1: LOAD AND PROCESS DATA ---

def extract_pdf_text(path):
    if not os.path.exists(path):
        print(f"[ERROR] PDF file not found: {path}")
        return ""
    print(f"Extracting PDF: {path}")
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    return text


def transcribe_audio(path):
    if not os.path.exists(path):
        print(f"[ERROR] Audio file not found: {path}")
        return ""
    print(f"Transcribing Audio: {path} (This may take a moment...)")
    model = whisper.load_model("base")
    result = model.transcribe(path)
    return result["text"]


# --- STEP 2: CHUNK THE TEXT ---

def chunk_text(text, chunk_size=300, overlap=50):
    if not text:
        return []
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')

    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # Rough estimation of words
        if len(current_chunk.split()) + len(sentence.split()) < chunk_size:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            # Simple overlap
            current_chunk = " ".join(current_chunk.split()[-overlap:]) + " " + sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks


# --- STEP 3: EMBED AND STORE ---

# --- STEP 3: EMBED AND STORE (UPDATED) ---

def ingest_to_qdrant(pdf_path=None, audio_path=None):
    all_text = ""
    if pdf_path:
        all_text += extract_pdf_text(pdf_path)
    if audio_path:
        all_text += transcribe_audio(audio_path)

    if not all_text.strip():
        print("No text extracted. Skipping ingestion.")
        return

    print("Chunking text...")
    chunks = chunk_text(all_text)
    print(f"Generated {len(chunks)} chunks.")

    print(f"Recreating collection '{COLLECTION_NAME}'...")

    # FIX: Replace deprecated recreate_collection with manual check/delete/create
    if client.collection_exists(collection_name=COLLECTION_NAME):
        client.delete_collection(collection_name=COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        content_payload_key="page_content"
    )

    print("Upserting vectors...")
    vector_store.add_texts(chunks)
    print("Ingestion complete!")

# --- STEP 4: RETRIEVE AND GENERATE ---

def get_rag_chain():
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        content_payload_key="page_content"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    template = """You are a helpful assistant. Use the following context to answer the question.
    If you don't know the answer based on the context, say you don't know. Your answer should be concise.

    CONTEXT:
    {context}

    QUESTION: 
    {question}

    ANSWER:"""

    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | local_llm
            | StrOutputParser()
    )
    return chain


# --- EXECUTION ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Chatbot with CLI Ingestion")
    parser.add_argument("--pdf", type=str, help="Path to PDF file for ingestion")
    parser.add_argument("--audio", type=str, help="Path to Audio file for ingestion")
    parser.add_argument("--query", type=str, help="Ask a single question immediately")
    parser.add_argument("--test", type=str, help="Run tests from assignment")

    args = parser.parse_args()

    # 1. Ingestion Phase
    if args.pdf or args.audio:
        ingest_to_qdrant(pdf_path=args.pdf, audio_path=args.audio)
        exit

    # 2. Query Phase
    rag_bot = get_rag_chain()

    if args.query:
        # Run single query from CLI
        print(f"\n--- QUERY: {args.query} ---")
        try:
            response = rag_bot.invoke(args.query)
            print(f"RESPONSE: {response}")
        except Exception as e:
            print(f"Error: {e}")
    if args.test:
        # Run the standard test suite if no specific query is provided
        print("\n--- Running Standard Test Suite ---")
        questions = [
            "What are the production 'Do's' for RAG?",
            "What is the difference between standard retrieval and the ColPali approach?",
            "Why is hybrid search better than vector-only search?"
        ]

        for q in questions:
            print(f"\n--- QUERY: {q} ---")
            try:
                response = rag_bot.invoke(q)
                print(f"RESPONSE: {response}")
            except Exception as e:
                print(f"Error: {e}")