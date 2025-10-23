import os
import uuid
import time
from fastapi import FastAPI, File, UploadFile, HTTPException
from pdf_utils import extract_pages_from_pdf_bytes, get_full_text
from embeddings_utils import embed_texts, configure_google_api
from vectorstore_utils import FaissStore
from qa_utils import ask_gemini
from concurrent.futures import ThreadPoolExecutor

UPLOAD_DIR = "uploaded_docs"
FAISS_DIR = "faiss_indexes"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

app = FastAPI()
DOC_STORE = {}
EMBED_DIM = 1536


@app.on_event("startup")
def load_existing_docs():
    """Load existing documents and FAISS indexes on startup."""
    print("🔄 Loading existing documents...")
    for filename in os.listdir(UPLOAD_DIR):
        if filename.endswith(".pdf"):
            doc_id = filename.replace(".pdf", "")
            path = os.path.join(UPLOAD_DIR, filename)
            with open(path, "rb") as f:
                pages = extract_pages_from_pdf_bytes(f.read(), debug=False)
            
            faiss_path = os.path.join(FAISS_DIR, f"faiss_{doc_id}.index")
            
            # Load FAISS index and chunks if they exist
            if os.path.exists(faiss_path):
                try:
                    store = FaissStore.load(faiss_path)
                    # Try to reconstruct chunks from the document
                    chunks = []
                    for page in pages:
                        for section in page["sections"]:
                            sec_title = section["title"]
                            sec_text = section["text"].strip()
                            if sec_text:
                                # Reconstruct chunks as they were created
                                chunks.append(f"{sec_title}: {sec_text}")
                    print(f"  ✅ Loaded {doc_id} with {len(chunks)} chunks")
                except Exception as e:
                    print(f"  ⚠️  Failed to load index for {doc_id}: {e}")
                    store = None
                    chunks = None
            else:
                store = None
                chunks = None
                print(f"  ⚠️  {doc_id} not processed (no FAISS index)")
            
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
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/documents")
def list_documents():
    """List all uploaded documents and their processing status."""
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
    """Get detailed status of a specific document."""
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
    """Upload a PDF file."""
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
    """
    Process document and create embeddings.
    
    Parameters:
    - doc_id: Document identifier
    - google_api_key: Google API key
    - chunk_size: Size of each text chunk
    - chunk_overlap: Overlap between chunks
    - include_section_title: If True, prepend section title to each chunk
    """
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


def summarize_section(title: str, text: str, google_api_key: str, 
                      model_name: str = "gemini-2.0-flash-exp") -> str:
    """Generate detailed summary for a single section."""
    
    words = text.split()
    if len(words) > 2000:
        text = " ".join(words[:2000]) + "...(truncated)"
    
    prompt = f"""Summarize this research paper section in 4-6 sentences.

Section: {title}
Content: {text}

Summary:"""

    try:
        answer = ask_gemini(
            prompt, 
            api_key=google_api_key, 
            model_name=model_name, 
            temperature=0.3,
            max_tokens=300
        )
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
    """
    Generate detailed summaries for each section/heading (sequential).
    
    Parameters:
    - doc_id: Document identifier
    - google_api_key: Google API key for Gemini
    - min_section_length: Minimum word count (default: 100)
    - delay_between_calls: Delay between API calls (default: 0.5s)
    - max_sections: Optional limit on sections to summarize
    """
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
                print(f"⏭️  Skipping short section: {sec_title} ({word_count} words)")
                continue
            
            if max_sections and len(section_summaries) >= max_sections:
                print(f"⏹️  Reached max sections limit ({max_sections})")
                break
            
            print(f"📝 Summarizing [{len(section_summaries) + 1}]: {sec_title} ({word_count} words)")
            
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
    """
    Fast parallel summarization - processes multiple sections simultaneously.
    
    Parameters:
    - doc_id: Document identifier
    - google_api_key: Google API key
    - min_section_length: Minimum words to summarize (default: 100)
    - max_workers: Number of parallel requests (default: 3, max: 5)
    """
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
        return {
            "doc_id": doc_id,
            "total_sections": 0,
            "summarized_sections": 0,
            "summaries": []
        }
    
    print(f"🚀 Fast summarization: {len(sections_to_process)} sections with {max_workers} workers")
    
    def process_section(section_data):
        title = section_data["title"]
        text = section_data["text"]
        print(f"📝 Summarizing: {title} ({section_data['word_count']} words)")
        
        summary = summarize_section(title, text, google_api_key)
        
        return {
            "page": section_data["page"],
            "section_index": section_data["section_index"],
            "title": title,
            "word_count": section_data["word_count"],
            "summary": summary,
            "original_text_preview": text[:200] + "..." if len(text) > 200 else text
        }
    
    max_workers = min(max_workers, 5)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        section_summaries = list(executor.map(process_section, sections_to_process))
    
    DOC_STORE[doc_id]["section_summaries"] = section_summaries
    
    print(f"✅ Completed {len(section_summaries)} summaries")
    
    return {
        "doc_id": doc_id,
        "total_sections": len(sections_to_process),
        "summarized_sections": len(section_summaries),
        "summaries": section_summaries
    }


@app.get("/summaries/{doc_id}")
def get_section_summaries(doc_id: str):
    """Retrieve stored section-wise summaries for a document."""
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    summaries = DOC_STORE[doc_id].get("section_summaries")
    if summaries is None:
        raise HTTPException(
            status_code=400,
            detail="No summaries found. Call /summarize endpoint first."
        )
    
    return {
        "doc_id": doc_id,
        "total_summaries": len(summaries),
        "summaries": summaries
    }


@app.get("/summaries/{doc_id}/markdown")
def get_summaries_as_markdown(doc_id: str):
    """Get section summaries formatted as markdown."""
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    summaries = DOC_STORE[doc_id].get("section_summaries")
    if summaries is None:
        raise HTTPException(
            status_code=400,
            detail="No summaries found. Call /summarize endpoint first."
        )
    
    lines = ["# Research Paper - Section Summaries\n"]
    
    for item in summaries:
        lines.append(f"\n## {item['title']}\n")
        lines.append(f"**Page:** {item['page']} | **Word Count:** {item['word_count']}\n")
        lines.append(f"\n### Summary\n")
        lines.append(f"{item['summary']}\n")
        lines.append("\n---\n")
    
    markdown_text = "\n".join(lines)
    
    return {
        "doc_id": doc_id,
        "markdown": markdown_text
    }


@app.post("/qa")
def ask_question(
    doc_id: str,
    question: str,
    google_api_key: str,
    top_k: int = 5,
    language: str = "en"
):
    """
    Ask a question about the document using RAG.
    
    Parameters:
    - doc_id: Document identifier
    - question: User's question
    - google_api_key: Google API key
    - top_k: Number of relevant chunks to retrieve (default: 5)
    - language: Response language (default: "en")
    """
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found")
    
    store = DOC_STORE[doc_id]["faiss_store"]
    chunks = DOC_STORE[doc_id]["chunks"]
    
    # Check if document has been processed
    if store is None or chunks is None:
        raise HTTPException(
            status_code=400, 
            detail="Document not processed. Please call /process endpoint first to create embeddings."
        )

    try:
        configure_google_api(google_api_key)
        q_vec = embed_texts([question], api_key=google_api_key)[0]
    except Exception as e:
        raise HTTPException(status_code=500, 
                          detail=f"Failed to generate embeddings: {e}")

    results = store.search(q_vec, top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No relevant chunks found")

    chunks_for_prompt = []
    section_titles = []

    for metadata, score in results:
        chunk_idx = metadata.get("chunk_index")
        if chunk_idx is None:
            continue
        
        # Validate chunk index
        if chunk_idx >= len(chunks):
            print(f"⚠️  Warning: chunk_idx {chunk_idx} out of range (max: {len(chunks)-1})")
            continue
        
        chunk_text = chunks[chunk_idx]
        section_title = metadata.get("section_title", "Unknown Section")
        
        if metadata.get("has_title_prefix", False):
            chunks_for_prompt.append(chunk_text)
        else:
            chunks_for_prompt.append(f"{section_title}: {chunk_text}")
        
        section_titles.append(section_title)

    if not chunks_for_prompt:
        raise HTTPException(status_code=500, 
                          detail="No valid text chunks to include in prompt")

    context_text = "\n\n---\n\n".join(chunks_for_prompt)
    if len(context_text) > 4000:
        context_text = context_text[:4000] + "\n...(truncated)"

    prompt = f"""You are a document Q&A assistant. Answer using ONLY the context below.

RULES:
- Provide a direct answer in 3-5 sentences
- Be specific and factual
- No extra explanations or introductions
- If not in context, say "Information not available"

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER (3-5 sentences):"""
    
    if language != "en":
        prompt += f"\n\nAnswer in {language}."

    answer = ask_gemini(
        prompt, 
        api_key=google_api_key, 
        temperature=0.3,
        max_tokens=500
    )

    return {
        "answer": answer,
        "used_sections": list(set(section_titles)),
        "relevance_scores": [float(score) for _, score in results],
        "num_chunks_used": len(chunks_for_prompt)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)