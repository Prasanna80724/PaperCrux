import google.generativeai as genai

def configure_genai(api_key: str):
    """Configure Google Generative AI with API key."""
    genai.configure(api_key=api_key)

def summarize_text(text: str, api_key: str, model_name: str = "gemini-2.5-pro",
                   level: str = "medium") -> str:
    """
    Legacy function - summarizes entire text.
    Kept for backward compatibility.
    """
    configure_genai(api_key)
    if level == "short":
        prompt = f"Provide a concise 3-5 sentence summary of the following text:\n\n{text}"
    elif level == "detailed":
        prompt = f"Write a detailed multi-paragraph summary of the following document:\n\n{text}"
    else:
        prompt = f"Summarize the following text clearly and coherently:\n\n{text}"
    
    model = genai.GenerativeModel(model_name)
    try:
        resp = model.generate_content(prompt, generation_config={"temperature": 0.3})
        return getattr(resp, "text", "⚠️ No summary returned")
    except Exception as e:
        return f"⚠️ Summarization failed: {e}"


def summarize_section(title: str, text: str, api_key: str, 
                      model_name: str = "gemini-2.5-pro") -> str:
    """
    Generate detailed summary for a single section with its heading.
    
    Args:
        title: Section heading/title
        text: Section content
        api_key: Google AI API key
        model_name: Model to use for summarization
    
    Returns:
        Detailed summary text for the section
    """
    configure_genai(api_key)
    
    prompt = f"""You are summarizing a section from a research paper.

Section Title: {title}

Section Content:
{text}

Provide a detailed, comprehensive summary of this section that:
1. Captures all key points and main ideas
2. Includes important findings, methods, or conclusions mentioned
3. Maintains technical accuracy and preserves important terminology
4. Is well-structured with clear, complete sentences
5. Ranges from 5-8 sentences depending on the complexity and length of the content

Write the summary in a professional academic tone.

Summary:"""
    
    model = genai.GenerativeModel(model_name)
    try:
        resp = model.generate_content(
            prompt, 
            generation_config={
                "temperature": 0.3,
                "top_p": 0.95,
                "max_output_tokens": 500
            }
        )
        return getattr(resp, "text", "⚠️ No summary generated")
    except Exception as e:
        return f"⚠️ Summarization failed: {str(e)}"


def batch_summarize_sections(sections: list, api_key: str, 
                             model_name: str = "gemini-2.5-pro",
                             delay: float = 1.0) -> list:
    """
    Summarize multiple sections with rate limiting.
    
    Args:
        sections: List of dicts with 'title' and 'text' keys
        api_key: Google AI API key
        model_name: Model to use
        delay: Delay between API calls in seconds
    
    Returns:
        List of summaries in the same order as input sections
    """
    import time
    
    summaries = []
    for i, section in enumerate(sections):
        title = section.get("title", f"Section {i+1}")
        text = section.get("text", "")
        
        if len(text.split()) < 20:  # Skip very short sections
            summaries.append({
                "title": title,
                "summary": "Section too short to summarize.",
                "status": "skipped"
            })
            continue
        
        print(f"Processing section {i+1}/{len(sections)}: {title}")
        summary = summarize_section(title, text, api_key, model_name)
        
        summaries.append({
            "title": title,
            "summary": summary,
            "status": "success" if not summary.startswith("⚠️") else "error"
        })
        
        # Rate limiting
        if i < len(sections) - 1:  # Don't delay after last section
            time.sleep(delay)
    
    return summaries


def format_summaries_as_markdown(summaries: list, doc_title: str = "Research Paper") -> str:
    """
    Format section summaries as a markdown document.
    
    Args:
        summaries: List of summary dicts with 'title' and 'summary' keys
        doc_title: Title for the markdown document
    
    Returns:
        Formatted markdown string
    """
    lines = [f"# {doc_title} - Section Summaries\n"]
    
    for i, item in enumerate(summaries, 1):
        title = item.get("title", f"Section {i}")
        summary = item.get("summary", "No summary available")
        status = item.get("status", "unknown")
        
        lines.append(f"\n## {i}. {title}\n")
        
        if status == "skipped":
            lines.append(f"*{summary}*\n")
        elif status == "error":
            lines.append(f"**Error:** {summary}\n")
        else:
            lines.append(f"{summary}\n")
        
        lines.append("\n---\n")
    
    return "\n".join(lines)


def format_summaries_as_json(summaries: list) -> dict:
    """
    Format summaries as structured JSON.
    
    Args:
        summaries: List of summary dicts
    
    Returns:
        Dictionary with metadata and summaries
    """
    successful = sum(1 for s in summaries if s.get("status") == "success")
    
    return {
        "total_sections": len(summaries),
        "successful_summaries": successful,
        "failed_summaries": len(summaries) - successful,
        "summaries": summaries
    }