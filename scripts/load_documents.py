#!/usr/bin/env python3
"""
Load museum documents into vector database

Usage:
    python scripts/load_documents.py
    Or from project root: python -m scripts.load_documents
"""
import os
import sys
from pathlib import Path
from typing import List, Dict
import logging

# Add project root to Python path 
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import dependencies
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
    from dotenv import load_dotenv
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from services.embedding_client import build_embedding_client
    # Local imports
    from document_parsers import parse_document
    from text_chunker import chunk_text
except ImportError as e:
    logger.error(f"Missing dependency: {e}")
    logger.error("Please install: cd scripts && uv sync")
    sys.exit(1)

# Read the project-root .env so this script sees the same backend config as app.py.
load_dotenv(project_root / ".env")


class DocumentLoader:
    """Document Loader"""
    
    def __init__(
        self,
        data_dir: str = None,
        qdrant_url: str = None,
        collection_name: str = "museum_text",
        embedding_endpoint: str = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        # Default paths relative to project root
        if data_dir is None:
            data_dir = str(Path(__file__).parent.parent / "data")
        if qdrant_url is None:
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.data_dir = Path(data_dir)
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize vector database
        logger.info(f"Connecting to Qdrant at {qdrant_url}")
        self.vector_store = QdrantClient(url=qdrant_url)

        # Initialize embedding model (backend from EMBEDDING_BACKEND)
        self.embedding_model = build_embedding_client(endpoint_url=embedding_endpoint)
        logger.info(
            f"Using {self.embedding_model.backend} embedding endpoint: "
            f"{self.embedding_model.endpoint_url} (model={self.embedding_model.model})"
        )
        logger.info("✓ Initialization complete")
    
    def load_documents(self) -> List[Dict]:
        """Load all documents"""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        documents = []
        
        # Iterate through all document files
        for file_path in self.data_dir.iterdir():
            if file_path.suffix.lower() in [".pdf", ".docx"]:
                logger.info(f"\n{'='*60}")
                logger.info(f"Processing: {file_path.name}")
                logger.info(f"{'='*60}")
                
                try:
                    # Parse document
                    parsed_doc = parse_document(str(file_path))
                    
                    if not parsed_doc["content"]:
                        logger.warning(f"  ⚠️  No content extracted from {file_path.name}")
                        continue
                    
                    logger.info(f"  ✓ Extracted {len(parsed_doc['content'])} characters")
                    
                    # Chunk text
                    chunks = chunk_text(
                        parsed_doc["content"],
                        chunk_size=self.chunk_size,
                        overlap=self.chunk_overlap
                    )
                    logger.info(f"  ✓ Created {len(chunks)} chunks")
                    
                    # Add metadata to each chunk
                    for i, chunk in enumerate(chunks):
                        documents.append({
                            "text": chunk,
                            "metadata": {
                                "source": str(file_path),
                                "filename": file_path.name,
                                "type": parsed_doc["type"],
                                "chunk_id": i,
                                "total_chunks": len(chunks),
                                "parser": parsed_doc.get("parser", "unknown")
                            }
                        })
                    
                    logger.info(f"  ✓ Added {len(chunks)} document chunks")
                    
                except Exception as e:
                    logger.error(f"  ✗ Error processing {file_path.name}: {e}")
                    continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Total documents loaded: {len(documents)} chunks from {len(list(self.data_dir.glob('*.[pd]*')))} files")
        logger.info(f"{'='*60}\n")
        
        return documents
    
    def generate_embeddings(self, documents: List[Dict]) -> List:
        """Generate document embeddings"""
        logger.info("Generating embeddings...")
        
        texts = [doc["text"] for doc in documents]
        
        # Batch generation 
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            logger.info(f"  Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
            embeddings = self.embedding_model.encode(batch, show_progress_bar=False)
            all_embeddings.extend(embeddings)
        
        logger.info(f"✓ Generated {len(all_embeddings)} embeddings")
        return all_embeddings
    
    def store_in_database(self, documents: List[Dict], embeddings: List):
        """Store in vector database (recreate collection + upsert)."""
        logger.info("Storing in database...")

        vector_size = len(embeddings[0])

        # Recreate collection with cosine distance (clears existing data).
        if self.vector_store.collection_exists(self.collection_name):
            self.vector_store.delete_collection(self.collection_name)
        self.vector_store.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"  ✓ Recreated collection '{self.collection_name}' (dim={vector_size}, cosine)")

        # Build points: payload holds the raw text under `content` plus metadata.
        points = []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            payload = {"content": doc["text"], **doc["metadata"]}
            vector = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            points.append(PointStruct(id=i, vector=vector, payload=payload))

        # Upsert in batches to avoid oversized requests.
        batch_size = 256
        for i in range(0, len(points), batch_size):
            self.vector_store.upsert(
                collection_name=self.collection_name,
                points=points[i:i + batch_size],
            )

        logger.info(f"✓ Stored {len(documents)} documents in database")

    def verify_database(self):
        """Verify database content"""
        count = self.vector_store.count(self.collection_name).count
        logger.info(f"Total documents in database: {count}")
    
    def run(self):
        """Run complete loading process"""
        try:
            # 1. Load documents
            documents = self.load_documents()
            
            if not documents:
                logger.error("No documents loaded!")
                return False
            
            # 2. Generate embeddings
            embeddings = self.generate_embeddings(documents)
            
            # 3. Store in database
            self.store_in_database(documents, embeddings)
            
            # 4. Verify
            self.verify_database()
            
            logger.info("\n" + "="*60)
            logger.info("✅ Successfully loaded all documents to vector database!")
            logger.info("="*60)
            
            return True
            
        except Exception as e:
            logger.error(f"\n❌ Error during loading: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main function"""
    print("\n" + "="*60)
    print("  Museum Document Loader")
    print("  Loading documents to vector database...")
    print("="*60 + "\n")
    
    # Create loader and run (use default paths)
    loader = DocumentLoader(
        chunk_size=500,
        chunk_overlap=50
    )
    
    success = loader.run()
    
    if success:
        print("\n✅ All done! You can now use RAG.")
      
    else:
        print("\n❌ Failed to load documents. Check the logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()