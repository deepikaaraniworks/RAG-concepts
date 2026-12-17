
# ============================================================
# MULTI-QUERY RETRIEVER API
# FastAPI + Gradio + FAISS + Ollama + PyPDF
# ============================================================

import os
import json
import uuid
import shutil
import tempfile
from datetime import datetime

import numpy as np
import faiss
import ollama
import gradio as gr

from pypdf import PdfReader
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from gradio import mount_gradio_app


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = FastAPI(
    title="Multi-Query Retriever API",
    description="HR Policy Question Answering using Multi-Query Retrieval",
    version="1.0"
)

LLM_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FAISS_DIR = os.path.join(BASE_DIR, "faiss_db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

INDEX_PATH = os.path.join(FAISS_DIR, "index.faiss")
METADATA_PATH = os.path.join(FAISS_DIR, "metadata.json")

os.makedirs(FAISS_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# 2. GLOBAL VARIABLES
# ============================================================

index = None
metadata_store = []
retrieval_history = []


# ============================================================
# 3. LOAD EXISTING FAISS DATABASE
# ============================================================

def load_faiss_database():

    global index, metadata_store

    if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):

        try:
            index = faiss.read_index(INDEX_PATH)

            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                metadata_store = json.load(file)

            if index.ntotal != len(metadata_store):
                raise ValueError(
                    "FAISS index and metadata count do not match."
                )

            print("Existing FAISS database loaded successfully.")
            print("Total stored chunks:", index.ntotal)

        except Exception as e:

            print("Error loading FAISS database:", str(e))
            index = None
            metadata_store = []

    else:

        print("No existing FAISS database found.")
        print("A new database will be created after PDF upload.")


load_faiss_database()


# ============================================================
# 4. EXTRACT TEXT FROM PDF
# ============================================================

def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    return pages


# ============================================================
# 5. CREATE TEXT CHUNKS
# ============================================================

def create_chunks(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ============================================================
# 6. GENERATE EMBEDDINGS USING OLLAMA
# ============================================================

def generate_embeddings(texts):

    if not texts:
        raise ValueError("No text provided for embedding.")

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    embeddings = np.array(
        response.embeddings,
        dtype=np.float32
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    return embeddings


# ============================================================
# 7. SAVE FAISS DATABASE
# ============================================================

def save_faiss_database():

    if index is None:
        return

    faiss.write_index(index, INDEX_PATH)

    with open(METADATA_PATH, "w", encoding="utf-8") as file:

        json.dump(
            metadata_store,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("FAISS database saved successfully.")


# ============================================================
# 8. INGEST PDF INTO FAISS
# ============================================================

def ingest_pdf(pdf_path):

    global index, metadata_store

    if not os.path.exists(pdf_path):
        raise FileNotFoundError("PDF file not found.")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    pages = extract_text(pdf_path)

    if not pages:
        raise ValueError(
            "No readable text found. The PDF may be scanned or image-based."
        )

    document_chunks = []

    source_name = os.path.basename(pdf_path)

    for page_data in pages:

        page_number = page_data["page"]
        page_text = page_data["text"]

        chunks = create_chunks(page_text)

        for chunk_number, chunk in enumerate(chunks, start=1):

            document_chunks.append({

                "id": str(uuid.uuid4()),

                "source": source_name,

                "page": page_number,

                "chunk_number": chunk_number,

                "content": chunk

            })

    if not document_chunks:
        raise ValueError("No text chunks were created.")

    texts = [
        item["content"]
        for item in document_chunks
    ]

    embeddings = generate_embeddings(texts)

    # Create FAISS index for the first document
    if index is None:

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

    # Validate embedding dimension
    elif embeddings.shape[1] != index.d:

        raise ValueError(
            "Embedding dimension mismatch with existing FAISS database."
        )

    index.add(embeddings)

    metadata_store.extend(document_chunks)

    save_faiss_database()

    return len(document_chunks)


# ============================================================
# 9. GENERATE ALTERNATIVE QUERIES USING LLM
# ============================================================

def generate_alternative_queries(question):

    prompt = f"""
    You are an expert query reformulation assistant.

    Original user question:
    {question}

    Generate exactly 3 alternative search queries.

    The alternative queries must:
    1. Preserve the original meaning.
    2. Use different wording.
    3. Include relevant keywords.
    4. Help retrieve relevant HR policy information.

    Return only valid JSON in this format:

    {{
        "queries": [
            "Alternative query 1",
            "Alternative query 2",
            "Alternative query 3"
        ]
    }}
    """

    response = ollama.chat(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        format="json"
    )

    result = json.loads(response.message.content)

    queries = result.get("queries", [])

    if not isinstance(queries, list) or len(queries) != 3:
        raise ValueError(
            "The LLM did not return exactly 3 alternative queries."
        )

    if not all(isinstance(q, str) and q.strip() for q in queries):
        raise ValueError("The LLM returned an invalid alternative query.")

    return queries


# ============================================================
# 10. SEARCH FAISS DATABASE
# ============================================================

def search_faiss(query, top_k=3):

    if index is None or index.ntotal == 0:
        return []

    query_embedding = generate_embeddings([query])

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        document = metadata_store[int(idx)].copy()

        document["score"] = float(score)

        results.append(document)

    return results


# ============================================================
# 11. MULTI-QUERY RETRIEVER
# ============================================================

def multi_query_retriever(question):

    # Generate 3 alternative queries
    alternative_queries = generate_alternative_queries(question)

    # Original query + 3 alternatives
    all_queries = [question] + alternative_queries

    combined_results = {}

    # Search FAISS using every query
    for query in all_queries:

        retrieved_docs = search_faiss(
            query,
            top_k=3
        )

        for doc in retrieved_docs:

            document_id = doc["id"]

            # Deduplicate using document chunk ID
            if document_id not in combined_results:

                combined_results[document_id] = doc

            else:

                # Keep the highest similarity score
                if doc["score"] > combined_results[document_id]["score"]:

                    combined_results[document_id] = doc

    # Sort by similarity score
    final_documents = sorted(

        combined_results.values(),

        key=lambda x: x["score"],

        reverse=True

    )

    return alternative_queries, final_documents


# ============================================================
# 12. GENERATE FINAL ANSWER USING OLLAMA
# ============================================================

def generate_answer(question, retrieved_documents):

    if not retrieved_documents:

        return (
            "I could not find relevant information in the uploaded "
            "HR policy documents. Please upload a relevant document "
            "or ask another question."
        )

    context = ""

    for doc in retrieved_documents:

        context += f"""
        Source: {doc['source']}
        Page: {doc['page']}
        Chunk: {doc['chunk_number']}

        Content:
        {doc['content']}

        --------------------------------
        """

    prompt = f"""
    You are an HR policy assistant.

    Answer the employee's question using ONLY the provided context.

    Rules:
    1. Do not invent information.
    2. Do not use external knowledge.
    3. If the answer is not available in the context,
       clearly say that the information is not available
       in the uploaded HR policy documents.
    4. Provide a clear and understandable answer.
    5. Include source citations with page numbers.

    Retrieved Context:

    {context}

    Employee Question:

    {question}

    Provide the final answer:
    """

    response = ollama.chat(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]

    )

    return response.message.content


# ============================================================
# 13. COMPLETE MULTI-QUERY PROCESSING
# ============================================================

def process_multi_query(question):

    if index is None or index.ntotal == 0:

        raise ValueError(
            "No documents available. Upload an HR policy PDF first."
        )

    # Step 1: Generate alternative queries
    alternatives, retrieved_documents = multi_query_retriever(
        question
    )

    # Step 2: Generate final answer
    answer = generate_answer(
        question,
        retrieved_documents
    )

    # Step 3: Store retrieval history
    history_record = {

        "question": question,

        "alternatives": alternatives,

        "retrieved_documents": retrieved_documents,

        "answer": answer,

        "timestamp": datetime.now().isoformat()

    }

    retrieval_history.append(history_record)

    # Return complete result
    return {

        "question": question,

        "alternatives": alternatives,

        "retrieved_documents": retrieved_documents,

        "answer": answer

    }


# ============================================================
# 14. PYDANTIC REQUEST MODEL
# ============================================================

class QuestionRequest(BaseModel):

    question: str


# ============================================================
# 15. FASTAPI HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {

        "message": "Multi-Query Retriever API is running",

        "database": "FAISS",

        "llm": LLM_MODEL,

        "embedding_model": EMBED_MODEL,

        "total_chunks": index.ntotal if index is not None else 0

    }


# ============================================================
# 16. FASTAPI PDF UPLOAD ENDPOINT
# ============================================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
            dir=UPLOAD_DIR
        ) as temp_file:

            shutil.copyfileobj(file.file, temp_file)

            temp_path = temp_file.name

        total_chunks = ingest_pdf(temp_path)

        return {

            "message": "PDF uploaded and processed successfully",

            "filename": file.filename,

            "total_chunks": total_chunks,

            "total_database_chunks": (
                index.ntotal if index is not None else 0
            )

        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()


# ============================================================
# 17. FASTAPI MULTI-QUERY ENDPOINT
# ============================================================

@app.post("/multi-query")
def multi_query_endpoint(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = process_multi_query(question)

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# 18. FASTAPI RETRIEVAL HISTORY ENDPOINT
# ============================================================

@app.get("/retrieval-history")
def get_retrieval_history():

    return {

        "total_queries": len(retrieval_history),

        "history": retrieval_history

    }


# ============================================================
# 19. GRADIO PDF UPLOAD FUNCTION
# ============================================================

def gradio_upload_document(pdf_path):

    if pdf_path is None:

        return "Please select an HR policy PDF."

    try:

        total_chunks = ingest_pdf(pdf_path)

        return f"""
## Document Uploaded Successfully!

**Filename:** {os.path.basename(pdf_path)}

**New chunks created:** {total_chunks}

**Total chunks in FAISS:** {index.ntotal}

**Vector database:** FAISS
"""

    except Exception as e:

        return f"Upload failed: {str(e)}"


# ============================================================
# 20. GRADIO QUESTION-ANSWER FUNCTION
# ============================================================

def gradio_ask_question(question):

    if not question or not question.strip():

        return (
            "Please enter a question.",
            "",
            ""
        )

    if index is None or index.ntotal == 0:

        return (
            "Please upload an HR policy PDF first.",
            "",
            ""
        )

    try:

        result = process_multi_query(question.strip())

        # Alternative queries
        alternative_text = "\n".join(

            [
                f"{i}. {query}"
                for i, query in enumerate(
                    result["alternatives"],
                    start=1
                )
            ]

        )

        # Retrieved chunks
        retrieved_text = ""

        for i, doc in enumerate(
            result["retrieved_documents"],
            start=1
        ):

            retrieved_text += f"""
### Retrieved Chunk {i}

**Source:** {doc['source']}

**Page:** {doc['page']}

**Chunk Number:** {doc['chunk_number']}

**Similarity Score:** {doc['score']:.4f}

**Content:**

{doc['content']}

---
"""

        # Final answer
        final_answer = result["answer"]

        return (
            final_answer,
            alternative_text,
            retrieved_text
        )

    except Exception as e:

        return (
            f"Processing error: {str(e)}",
            "",
            ""
        )


# ============================================================
# 21. CREATE GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="Multi-Query HR Policy Assistant"
) as demo:

    gr.Markdown(
        """
        # Multi-Query HR Policy Assistant

        Upload an HR policy PDF and ask questions
        in different ways.

        **Technologies:** Ollama | FAISS | FastAPI | Gradio
        """
    )

    # --------------------------------------------------------
    # TAB 1: DOCUMENT UPLOAD
    # --------------------------------------------------------

    with gr.Tab("Upload HR Document"):

        gr.Markdown(
            "### Upload your HR policy PDF"
        )

        pdf_file = gr.File(

            label="Select HR Policy PDF",

            file_types=[".pdf"],

            type="filepath"

        )

        upload_button = gr.Button(
            "Upload Document",
            variant="primary"
        )

        upload_status = gr.Markdown()

        upload_button.click(

            fn=gradio_upload_document,

            inputs=pdf_file,

            outputs=upload_status

        )

    # --------------------------------------------------------
    # TAB 2: ASK QUESTIONS
    # --------------------------------------------------------

    with gr.Tab("Ask HR Questions"):

        gr.Markdown(
            "### Ask a question about the HR policy"
        )

        question_input = gr.Textbox(

            label="Employee Question",

            placeholder="What is the leave policy?",

            lines=2

        )

        ask_button = gr.Button(
            "Ask Question",
            variant="primary"
        )

        final_answer = gr.Markdown(
            label="Final Answer"
        )

        alternative_queries = gr.Markdown(
            label="Alternative Queries"
        )

        retrieved_chunks = gr.Markdown(
            label="Retrieved Document Chunks"
        )

        ask_button.click(

            fn=gradio_ask_question,

            inputs=question_input,

            outputs=[
                final_answer,
                alternative_queries,
                retrieved_chunks
            ]

        )


# ============================================================
# 22. MOUNT GRADIO INSIDE FASTAPI
# ============================================================

app = mount_gradio_app(

    app,

    demo,

    path="/gradio"

)

# ============================================================
# END OF APPLICATION
# ============================================================