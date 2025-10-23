from typing import List
import google.generativeai as genai

def configure_google_api(api_key: str):
    genai.configure(api_key=api_key)

def embed_texts(
    texts: List[str], api_key: str, model: str = "models/text-embedding-004"
) -> List[List[float]]:
    configure_google_api(api_key)
    vectors = []
    for t in texts:
        if not t.strip():
            vectors.append([0.0]*1536)
            continue
        try:
            resp = genai.embed_content(model=model, content=t)
            vectors.append(resp["embedding"])
        except Exception as e:
            print(f"⚠️ Embedding failed: {e}")
            vectors.append([0.0]*1536)
    return vectors
