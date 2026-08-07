"""
Document processing scripts 

Contains:
- document_parsers.py: Parse documents using PyMuPDF and python-docx
- text_chunker.py: text chunking
- load_documents.py: Load documents into vector database (main script)
- ../embedding_client.py: embedding generation, runpod or litellm backend (shared)

Main exports:
- DocumentLoader: Document loader class
- parse_document: Automatically parse PDF/DOCX
- chunk_text: text chunking
"""

# Import public interfaces from modules
from .document_parsers import (
    parse_document,         
    parse_pdf_with_pymupdf,  
    parse_docx             
)
from .text_chunker import chunk_text
from .load_documents import DocumentLoader, main  # Main loader

__all__ = [
    'parse_document',
    'parse_pdf_with_pymupdf', 
    'parse_docx',
    'chunk_text',
    'DocumentLoader',
    'main'
]
