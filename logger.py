"""
Logger for LLM Interactions
Logs RAG retrieval, prompts, and responses in a structured format
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class LLMInteractionLogger:
    """
    Logger for LLM interactions with RAG context
    """
    
    def __init__(self, log_dir: str = "./logs"):
        """
        Initialize structured logger
        
        Args:
            log_dir: Directory to save log files
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create daily log file
        self.current_date = datetime.now().strftime("%Y-%m-%d")
        self.log_file = self.log_dir / f"llm_interactions_{self.current_date}.jsonl"
        
        logger.info(f"Initialized LLM interaction logger: {self.log_file}")
    
    def log_interaction(
        self,
        session_id: str,
        user_query: str,
        audience: str,
        rag_enabled: bool,
        retrieved_documents: Optional[List[Dict]] = None,
        full_prompt_messages: List[Dict] = None,
        llm_response: str = "",
        response_time_ms: float = 0,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log a complete LLM interaction
        
        Args:
            session_id: Unique session identifier
            user_query: User's query text
            audience: Target audience (children/students/adults/experts)
            rag_enabled: Whether RAG was enabled
            retrieved_documents: Documents retrieved from RAG
            full_prompt_messages: Complete message list sent to LLM
            llm_response: Complete LLM response
            response_time_ms: Response time in milliseconds
            metadata: Additional metadata
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "user_query": user_query,
            "audience": audience,
            "rag_enabled": rag_enabled,
            "retrieved_documents": retrieved_documents or [],
            "full_prompt_messages": full_prompt_messages or [],
            "llm_response": llm_response,
            "response_time_ms": response_time_ms,
            "metadata": metadata or {}
        }
        
        # Write to log file 
        try:
            pretty_json = json.dumps(log_entry, ensure_ascii=False, indent=2)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(pretty_json + "\n\n")
            
            logger.debug(f"Logged interaction: session={session_id}, query_length={len(user_query)}, response_length={len(llm_response)}")
        except Exception as e:
            logger.error(f"Failed to write interaction log: {e}")


# Global logger instance
_interaction_logger = None


def get_interaction_logger() -> LLMInteractionLogger:
    """
    Get or create global interaction logger instance
    
    Returns:
        LLMInteractionLogger instance
    """
    global _interaction_logger
    
    if _interaction_logger is None:
        _interaction_logger = LLMInteractionLogger()
    
    return _interaction_logger

