"""
Document Parsers - Parse documents using PyMuPDF and python-docx
"""
import os
from pathlib import Path
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


def parse_pdf_with_pymupdf(file_path: str) -> Dict:
    """
    Args:
        file_path: PDF file path
        
    Returns:
        Dict with content, metadata, etc.
    """
    try:
        import fitz  
        
        logger.info(f"Parsing PDF with PyMuPDF: {file_path}")
        
        doc = fitz.open(file_path)
        text_parts = []
        total_pages = len(doc)
        
        # Extract text page by page
        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        
        full_text = "\n\n".join(text_parts)
        
        logger.info(f"Successfully parsed PDF: {len(full_text)} characters from {total_pages} pages")
        
        # Save data before closing the document
        result = {
            "content": full_text,
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "pdf",
            "pages": total_pages,
            "parser": "PyMuPDF"
        }
        
        doc.close()
        
        return result
        
    except ImportError:
        logger.error("PyMuPDF (fitz) not installed. Install with: pip install pymupdf")
        return {
            "content": "",
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "pdf",
            "error": "PyMuPDF not installed"
        }
    except Exception as e:
        logger.error(f"Error parsing PDF with PyMuPDF ({file_path}): {e}")
        return {
            "content": "",
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "pdf",
            "error": str(e)
        }


def parse_docx(file_path: str) -> Dict:
    """    
    Args:
        file_path: DOCX file path
        
    Returns:
        Dict with content, metadata.
    """
    try:
        from docx import Document
        
        logger.info(f"Parsing DOCX with python-docx: {file_path}")
        
        doc = Document(file_path)
        text_parts = []
        
        # Extract paragraphs
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                text_parts.append(text)
        
        # Extract tables
        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    table_text.append(row_text)
            if table_text:
                text_parts.append("\n[Table]\n" + "\n".join(table_text) + "\n[/Table]\n")
        
        full_text = "\n\n".join(text_parts)
        
        logger.info(f"Successfully parsed DOCX: {len(full_text)} characters")
        
        return {
            "content": full_text,
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "docx",
            "paragraphs": len(doc.paragraphs),
            "tables": len(doc.tables),
            "parser": "python-docx"
        }
        
    except ImportError:
        logger.error("python-docx not installed. Install with: pip install python-docx")
        return {
            "content": "",
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "docx",
            "error": "python-docx not installed"
        }
    except Exception as e:
        logger.error(f"Error parsing DOCX ({file_path}): {e}")
        return {
            "content": "",
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": "docx",
            "error": str(e)
        }


def parse_document(file_path: str) -> Dict:
    """
    Unified entry point: Automatically select appropriate parser based on file type
    
    Supported formats:
    - PDF (.pdf) - PyMuPDF
    - DOCX (.docx) - python-docx
    
    Args:
        file_path: Document file path
        
    Returns:
        Dict with content and metadata
    """
    file_path = str(file_path)  # Ensure it's a string
    file_ext = Path(file_path).suffix.lower()
    
    if file_ext == ".pdf":
        return parse_pdf_with_pymupdf(file_path)
    elif file_ext == ".docx":
        return parse_docx(file_path)
    else:
        logger.warning(f"Unsupported file type: {file_ext}")
        return {
            "content": "",
            "source": file_path,
            "filename": os.path.basename(file_path),
            "type": file_ext,
            "error": f"Unsupported file type: {file_ext}"
        }
