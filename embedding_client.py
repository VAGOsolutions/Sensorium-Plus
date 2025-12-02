"""
RunPod Embedding Client
Generate text embeddings with Qwen 3 0.6B model hosted on RunPod
"""
import httpx
import numpy as np
from typing import List, Union
import logging

logger = logging.getLogger(__name__)


class RunPodEmbeddingClient:
    """
    Client for generating embeddings with RunPod endpoint
    """
    
    def __init__(self, endpoint_url: str = "<embedding-endpoint>"):
        """
        Initialize RunPod embedding client
        
        Args:
            endpoint_url: RunPod endpoint URL
        """
        self.endpoint_url = endpoint_url.rstrip('/')
        self.embedding_endpoint = f"{self.endpoint_url}/v1/embeddings"
        logger.info(f"Initialized RunPod Embedding Client: {self.endpoint_url}")
    
    def encode(
        self, 
        sentences: Union[str, List[str]], 
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True
    ) -> np.ndarray:
        """
        Generate text embeddings
        
        Args:
            sentences: Single text string or list of texts
            batch_size: Batch size
            show_progress_bar: Whether to show progress bar
            convert_to_numpy: Whether to convert to numpy array
            
        Returns:
            Embedding vector array
        """
        # Unify processing as list
        if isinstance(sentences, str):
            sentences = [sentences]
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i+batch_size]
            
            try:
                # Call RunPod API
                with httpx.Client(timeout=120.0) as client:
                    response = client.post(
                        self.embedding_endpoint,
                        json={
                            "model": "Qwen/Qwen3-Embedding-0.6B",
                            "input": batch
                        }
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        # Extract embedding vectors
                        embeddings = [item["embedding"] for item in data["data"]]
                        all_embeddings.extend(embeddings)
                    else:
                        error_msg = f"RunPod API error: {response.status_code} - {response.text}"
                        logger.error(error_msg)
                        raise RuntimeError(error_msg)
                        
            except httpx.HTTPError as e:
                error_msg = f"HTTP error calling RunPod embedding API: {e}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            except Exception as e:
                error_msg = f"Error calling RunPod embedding API: {e}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e
        
        # Convert to numpy array
        if convert_to_numpy:
            return np.array(all_embeddings)
        else:
            return all_embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get embedding vector dimension
        """
        try:
            test_embedding = self.encode("test", convert_to_numpy=True)
            return test_embedding.shape[1] if len(test_embedding.shape) > 1 else len(test_embedding[0])
        except:
            return 1024 


# Also available as a function for backward compatibility
def get_embedding_model(endpoint_url: str = "<embedding-endpoint>"):
    """
    Get embedding model instance
    
    Args:
        endpoint_url: RunPod endpoint URL
        
    Returns:
        RunPodEmbeddingClient instance
    """
    return RunPodEmbeddingClient(endpoint_url)