import os
import uuid
import time
from fastapi import FastAPI, File, UploadFile, HTTPException
from pdf_utils import extract_pages_from_pdf_bytes, get_full_text
from embeddings_utils import embed_texts, configure_google_api
from vectorstore_utils import FaissStore
from qa_utils import ask_gemini
from concurrent.futures import ThreadPoolExecutor
from pymongo import MongoClient
from datetime import datetime

app = FastAPI()

# MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "document_db")
client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
summaries_col = db["summaries"]
print("✅ MongoDB connected")

UPLOAD_DIR = "uploaded_docs"
FAISS_DIR = "faiss_indexes"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

DOC_STORE = {}
EMBED_DIM = 1536


@app.on_event("startup")
def load_existing_docs():
    for filename in os.listdir(UPLOAD_DIR):
        if filename.endswith(".pdf"):
            doc_id = filename.replace(".pdf", "")
            path = os.path.join(UPLOAD_DIR, filename)
            with open(path, "rb") as f:
                pages = extract_pages_from_pdf_bytes(f.read(), debug=False)
            
            faiss_path = os.path.join(FAISS_DIR, f"faiss_{doc_id}.index")
            if os.path.exists(faiss_path):
                try:
                    store = FaissStore.load(faiss_path)
                    chunks = []
                    for page in pages:
                        for section in page["sections"]:
                            sec_title = section["title"]
                            sec_text = section["text"].strip()
                            if sec_text:
                                chunks.append(f"{sec_title}: {sec_text}")
                    print(f"✅ Loaded {doc_id} with {len(chunks)} chunks")
                except Exception as e:
                    print(f"⚠️ Failed to load index for {doc_id}: {e}")
                    store = None
                    chunks = None
            else:
                store = None
                chunks = None
                print(f"⚠️ {doc_id} not processed (no FAISS index)")
            
            DOC_STORE[doc_id] = {
                "raw_pages": pages,
                "chunks": chunks,
                "faiss_store": store,
                "section_summaries": None,
                "path": path
            }
    print(f"✅ Loaded {len(DOC_STORE)} documents")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    documents = []
    for doc_id, data in DOC_STORE.items():
        documents.append({
            "doc_id": doc_id,
            "n_pages": len(data["raw_pages"]),
            "processed": data["faiss_store"] is not None,
            "has_summaries": data["section_summaries"] is not None,
            "n_chunks": len(data["chunks"]) if data["chunks"] else 0
        })
    return {"total_documents": len(documents), "documents": documents}


@app.get("/documents/{doc_id}/status")
def get_document_status(doc_id: str):
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    data = DOC_STORE[doc_id]
    sections = []
    for page in data["raw_pages"]:
        for section in page["sections"]:
            sections.append({
                "title": section["title"],
                "word_count": len(section["text"].split())
            })
    
    return {
        "doc_id": doc_id,
        "n_pages": len(data["raw_pages"]),
        "n_sections": len(sections),
        "sections": sections,
        "processed": data["faiss_store"] is not None,
        "n_chunks": len(data["chunks"]) if data["chunks"] else 0,
        "has_summaries": data["section_summaries"] is not None,
        "n_summaries": len(data["section_summaries"]) if data["section_summaries"] else 0
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    
    contents = await file.read()
    doc_id = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"{doc_id}.pdf")
    
    with open(path, "wb") as f:
        f.write(contents)
    
    pages = extract_pages_from_pdf_bytes(contents, debug=True)
    DOC_STORE[doc_id] = {
        "raw_pages": pages,
        "chunks": None,
        "faiss_store": None,
        "section_summaries": None,
        "path": path
    }
    
    total_sections = sum(len(p["sections"]) for p in pages)
    print(f"✅ Extracted {total_sections} sections from {len(pages)} pages")
    
    return {"doc_id": doc_id, "n_pages": len(pages), "n_sections": total_sections}


@app.post("/process")
def process_document(
    doc_id: str,
    google_api_key: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    include_section_title: bool = True
):
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")

    configure_google_api(google_api_key)
    pages = DOC_STORE[doc_id]["raw_pages"]

    chunks = []
    metadatas = []
    chunk_index = 0

    for page_idx, page in enumerate(pages):
        for sec_idx, section in enumerate(page["sections"]):
            sec_title = section["title"]
            sec_text = section["text"].strip()
            if not sec_text:
                continue

            i, L = 0, len(sec_text)
            while i < L:
                chunk_text = sec_text[i:i+chunk_size].strip()
                if not chunk_text:
                    i += chunk_size - chunk_overlap
                    continue
                
                if include_section_title:
                    chunk_with_context = f"{sec_title}: {chunk_text}"
                else:
                    chunk_with_context = chunk_text
                
                chunks.append(chunk_with_context)
                metadatas.append({
                    "chunk_index": chunk_index,
                    "page_index": page_idx,
                    "section_index": sec_idx,
                    "section_title": sec_title,
                    "snippet": chunk_text[:120],
                    "has_title_prefix": include_section_title
                })
                
                chunk_index += 1
                i += chunk_size - chunk_overlap

    if not chunks:
        raise HTTPException(status_code=400, detail="No valid text chunks to process")

    vectors = embed_texts(chunks, api_key=google_api_key)
    if not vectors or all(sum(v) == 0 for v in vectors):
        raise HTTPException(status_code=500, detail="Failed to generate embeddings")

    dim = len(vectors[0])
    store = FaissStore(dim)
    store.add(vectors, metadatas)

    faiss_path = os.path.join(FAISS_DIR, f"faiss_{doc_id}.index")
    store.save(faiss_path)

    DOC_STORE[doc_id].update({"chunks": chunks, "faiss_store": store})
    
    return {
        "doc_id": doc_id,
        "n_chunks": len(chunks),
        "dim": dim,
        "section_aware": include_section_title
    }


def save_summaries_to_mongo(doc_id: str, section_summaries: list):
    if not section_summaries:
        return
    record = {
        "doc_id": doc_id,
        "summaries": section_summaries,
        "n_sections": len(section_summaries),
        "created_at": datetime.utcnow()
    }
    summaries_col.update_one({"doc_id": doc_id}, {"$set": record}, upsert=True)


def summarize_section(title: str, text: str, google_api_key: str, 
                      model_name: str = "gemini-2.0-flash-exp") -> str:
    words = text.split()
    if len(words) > 2000:
        text = " ".join(words[:2000]) + "...(truncated)"
    
    prompt = f"Summarize this research paper section in 4-6 sentences.\nSection: {title}\nContent: {text}\nSummary:"
    try:
        answer = ask_gemini(prompt, api_key=google_api_key, model_name=model_name, temperature=0.3, max_tokens=300)
        return answer
    except Exception as e:
        return f"⚠️ Failed to summarize: {str(e)}"


@app.post("/summarize")
def summarize_document_by_sections(
    doc_id: str,
    google_api_key: str,
    min_section_length: int = 100,
    delay_between_calls: float = 0.5,
    max_sections: int = None
):
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    configure_google_api(google_api_key)
    pages = DOC_STORE[doc_id]["raw_pages"]
    
    section_summaries = []
    total_sections = 0
    skipped_sections = 0
    
    for page_idx, page in enumerate(pages):
        for sec_idx, section in enumerate(page["sections"]):
            total_sections += 1
            sec_title = section["title"]
            sec_text = section["text"].strip()
            
            word_count = len(sec_text.split())
            if word_count < min_section_length:
                skipped_sections += 1
                continue
            
            if max_sections and len(section_summaries) >= max_sections:
                break
            
            summary = summarize_section(sec_title, sec_text, google_api_key)
            
            section_summaries.append({
                "page": page_idx + 1,
                "section_index": sec_idx,
                "title": sec_title,
                "word_count": word_count,
                "summary": summary,
                "original_text_preview": sec_text[:200] + "..." if len(sec_text) > 200 else sec_text
            })
            time.sleep(delay_between_calls)
        
        if max_sections and len(section_summaries) >= max_sections:
            break
    
    DOC_STORE[doc_id]["section_summaries"] = section_summaries
    save_summaries_to_mongo(doc_id, section_summaries)
    
    return {
        "doc_id": doc_id,
        "total_sections": total_sections,
        "summarized_sections": len(section_summaries),
        "skipped_sections": skipped_sections,
        "summaries": section_summaries
    }


@app.post("/summarize-fast")
async def summarize_document_parallel(
    doc_id: str,
    google_api_key: str,
    min_section_length: int = 100,
    max_workers: int = 3
):
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    configure_google_api(google_api_key)
    pages = DOC_STORE[doc_id]["raw_pages"]
    
    sections_to_process = []
    for page_idx, page in enumerate(pages):
        for sec_idx, section in enumerate(page["sections"]):
            word_count = len(section["text"].split())
            if word_count >= min_section_length:
                sections_to_process.append({
                    "page": page_idx + 1,
                    "section_index": sec_idx,
                    "title": section["title"],
                    "text": section["text"].strip(),
                    "word_count": word_count
                })
    
    if not sections_to_process:
        return {"doc_id": doc_id, "total_sections": 0, "summarized_sections": 0, "summaries": []}
    
    def process_section(section_data):
        summary = summarize_section(section_data["title"], section_data["text"], google_api_key)
        return {
            "page": section_data["page"],
            "section_index": section_data["section_index"],
            "title": section_data["title"],
            "word_count": section_data["word_count"],
            "summary": summary,
            "original_text_preview": section_data["text"][:200] + "..." if len(section_data["text"]) > 200 else section_data["text"]
        }
    
    max_workers = min(max_workers, 5)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        section_summaries = list(executor.map(process_section, sections_to_process))
    
    DOC_STORE[doc_id]["section_summaries"] = section_summaries
    save_summaries_to_mongo(doc_id, section_summaries)
    
    return {
        "doc_id": doc_id,
        "total_sections": len(sections_to_process),
        "summarized_sections": len(section_summaries),
        "summaries": section_summaries
    }


# Keep the rest of your QA and markdown endpoints unchanged
# ...


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
