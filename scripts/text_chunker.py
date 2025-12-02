"""
Text Chunker - Split long text into chunks suitable for vector retrieval
"""
from typing import List
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Args:
        text: Original text
        chunk_size: Maximum characters per chunk (default 500)
        overlap: Overlap characters between chunks (default 50)
        
    Returns:
        List of text chunks
    """
    # Use langchain's recursive splitter
    # It splits based on paragraph, sentence, word priority to maintain semantic integrity
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=[
            "\n\n",  
            "\n",    
            ". ",   
            "! ",   
            "? ",    
            "; ",   
            ", ",   
            " ",    
            ""   
        ],
        keep_separator=True  # Keep separators to maintain natural text flow
    )
    
    chunks = splitter.split_text(text)
    logger.info(f"Split German text into {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
    
    return chunks
