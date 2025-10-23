from pypdf import PdfReader
from io import BytesIO
from typing import List, Dict
import re

def extract_pages_from_pdf_bytes(pdf_bytes: bytes, debug: bool = False) -> List[dict]:
    """
    Extract text from PDF with improved heading detection.
    Processes entire document first, then splits into pages.
    
    Args:
        pdf_bytes: PDF file content as bytes
        debug: If True, print detected headings
    
    Returns:
        List of page dicts with sections
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    
    # First pass: Extract all text from entire document
    full_text = ""
    page_boundaries = [0]  # Track where each page starts in full text
    
    for page in reader.pages:
        page_text = page.extract_text() or ""
        full_text += page_text + "\n"
        page_boundaries.append(len(full_text))
    
    # Stricter heading patterns - only match real section headings
    heading_patterns = [
        re.compile(r"^\d+\.?\s+[A-Z][a-zA-Z\s]+$"),          # "1. Introduction"
        re.compile(r"^\d+\.\d+\.?\s+[A-Z][a-zA-Z\s]+$"),     # "1.1 Subsection"
        re.compile(r"^[IVX]+\.?\s+[A-Z][a-zA-Z\s]+$"),       # "I. Introduction"
    ]
    
    # Known section keywords for academic papers
    section_keywords = [
        'abstract', 'introduction', 'background', 'related work', 'literature review',
        'methodology', 'methods', 'materials and methods', 'approach',
        'implementation', 'experiments', 'experimental setup',
        'results', 'findings', 'evaluation', 'analysis',
        'discussion', 'conclusion', 'conclusions', 'future work',
        'acknowledgments', 'acknowledgements', 'references', 'bibliography', 'appendix'
    ]
    
    def is_valid_heading(line: str) -> bool:
        """Check if a line is a valid section heading."""
        line = line.strip()
        if not line or len(line) < 3 or len(line) > 100:
            return False
        
        # Skip lines with special characters that indicate metadata
        if any(char in line for char in [':', '*', ',', '(', ')', '[', ']', '@', '©', ';']):
            return False
        
        # Skip lines that are just numbers or dates
        if line.replace('.', '').replace(' ', '').isdigit():
            return False
        
        # Check numbered patterns (1. Introduction, 2.1 Methods)
        for pattern in heading_patterns:
            if pattern.match(line):
                return True
        
        # Check if it matches common section keywords (case-insensitive)
        line_lower = line.lower().strip()
        for keyword in section_keywords:
            if line_lower == keyword:
                return True
            # Allow numbered versions like "1 introduction"
            if re.match(rf"^\d+\.?\s+{re.escape(keyword)}$", line_lower):
                return True
        
        # Check for ALL CAPS headings with at least 3 words
        if line.isupper() and len(line.split()) >= 3 and len(line.split()) <= 8:
            # But not if it's a table row or list of numbers
            if not any(char.isdigit() for char in line):
                return True
        
        return False
    
    # Second pass: Detect all sections from full document
    lines = full_text.split("\n")
    all_sections = []
    current_title = None
    current_text = []
    
    for line in lines:
        line_stripped = line.strip()
        
        # Skip empty lines
        if not line_stripped:
            continue
        
        # Check if this is a heading
        if is_valid_heading(line_stripped):
            # Save previous section if it exists
            if current_title and current_text:
                all_sections.append({
                    "title": current_title,
                    "text": "\n".join(current_text).strip()
                })
                current_text = []
            
            # Start new section
            current_title = line_stripped
            if debug:
                print(f"📋 Detected section: {current_title}")
        else:
            # This is regular text
            if current_title:
                current_text.append(line_stripped)
    
    # Add final section
    if current_title and current_text:
        all_sections.append({
            "title": current_title,
            "text": "\n".join(current_text).strip()
        })
    
    # If no sections detected, create one section with all content
    if not all_sections:
        all_sections.append({
            "title": "Document Content",
            "text": full_text.strip()
        })
    
    # Third pass: Organize sections by pages
    # For simplicity, assign all sections to page 1
    # (Since we're processing document-level sections, page boundaries don't matter much)
    pages = [{"sections": all_sections}]
    
    if debug:
        print(f"\n✅ Total sections detected: {len(all_sections)}")
    
    return pages


def get_full_text(pages: List[dict]) -> str:
    """
    Join all sections for full document text.
    """
    all_text = []
    for page in pages:
        for sec in page["sections"]:
            all_text.append(f"{sec['title']}\n{sec['text']}")
    return "\n\n".join(all_text)


def debug_print_sections(pages: List[dict]):
    """
    Print all detected sections for debugging.
    """
    print("\n" + "="*60)
    print("DETECTED SECTIONS:")
    print("="*60)
    
    for page_idx, page in enumerate(pages):
        print(f"\n📄 Page {page_idx + 1}:")
        for sec_idx, section in enumerate(page["sections"]):
            title = section["title"]
            text_preview = section["text"][:100].replace("\n", " ")
            word_count = len(section["text"].split())
            print(f"  [{sec_idx + 1}] {title}")
            print(f"      Words: {word_count}")
            print(f"      Preview: {text_preview}...")
    
    print("\n" + "="*60)


# Example usage for testing
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python pdf_utils.py <pdf_file>")
        sys.exit(1)
    
    # Test with a sample PDF
    with open(sys.argv[1], "rb") as f:
        pdf_bytes = f.read()
    
    pages = extract_pages_from_pdf_bytes(pdf_bytes, debug=True)
    debug_print_sections(pages)