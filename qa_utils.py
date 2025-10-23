from typing import List
import google.generativeai as genai

def configure_google_api(api_key: str):
    """Configure Google Generative AI."""
    genai.configure(api_key=api_key)


def build_prompt(context_chunks: List[str], question: str, language: str = "en") -> str:
    """
    Build a prompt for Q&A.
    
    Args:
        context_chunks: List of relevant text chunks
        question: User's question
        language: Response language
    
    Returns:
        Formatted prompt string
    """
    if not context_chunks:
        raise ValueError("No context chunks provided.")
    
    ctx = "\n\n---\n\n".join(context_chunks)
    
    prompt = f"""You are a document Q&A assistant. Answer the question using ONLY the context provided below.

CRITICAL INSTRUCTIONS:
- Provide a direct answer in 3-5 sentences
- Be specific and factual
- Do not add information not present in the context
- If the answer is not in the context, say "Information not available in the provided context"

CONTEXT:
{ctx}

QUESTION:
{question}

ANSWER (3-5 sentences):"""
    
    if language != "en":
        prompt += f"\n\nProvide the answer in {language}."
    
    return prompt


def ask_gemini(
    prompt: str,
    api_key: str,
    model_name: str = "gemini-2.0-flash-exp",
    max_tokens: int = 500,
    temperature: float = 0.3
) -> str:
    """
    Query Gemini with safety handling.
    
    Args:
        prompt: The prompt to send
        api_key: Google API key
        model_name: Model to use
        max_tokens: Maximum output tokens
        temperature: Generation temperature
    
    Returns:
        Generated text response
    """
    configure_google_api(api_key)
    
    # Safety settings to reduce blocking
    safety_settings = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_NONE"
        }
    ]
    
    model = genai.GenerativeModel(model_name)
    
    try:
        resp = model.generate_content(
            prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
                "top_p": 0.95,
                "top_k": 40
            },
            safety_settings=safety_settings
        )
        
        # Check if response has text
        if hasattr(resp, 'text') and resp.text:
            return resp.text
        
        # Handle blocked responses
        if hasattr(resp, 'prompt_feedback'):
            return f"⚠️ Response blocked by safety filters. Reason: {resp.prompt_feedback}"
        
        # Check candidates
        if hasattr(resp, 'candidates') and resp.candidates:
            candidate = resp.candidates[0]
            if hasattr(candidate, 'content') and candidate.content.parts:
                return candidate.content.parts[0].text
            if hasattr(candidate, 'finish_reason'):
                reasons = {
                    1: "STOP (completed normally)",
                    2: "MAX_TOKENS (reached token limit)",
                    3: "SAFETY (blocked by safety filters)",
                    4: "RECITATION (blocked due to citation)",
                    5: "OTHER"
                }
                reason = reasons.get(candidate.finish_reason, f"Unknown ({candidate.finish_reason})")
                return f"⚠️ Response incomplete. Reason: {reason}"
        
        return "⚠️ No valid response generated"
        
    except Exception as e:
        error_msg = str(e)
        
        # Provide helpful error messages
        if "API key" in error_msg:
            return "⚠️ Invalid API key. Please check your Google API key."
        elif "quota" in error_msg.lower():
            return "⚠️ API quota exceeded. Please try again later."
        elif "model" in error_msg.lower():
            return f"⚠️ Model error. Try using 'gemini-2.0-flash-exp' or 'gemini-1.5-flash'"
        else:
            return f"⚠️ Error: {error_msg}"