import logging
from typing import Optional

from llama_index.core import VectorStoreIndex

from app.ingestion.pdf_loader import load_resume_documents
from app.vector_store.chroma_store import chroma_store_service

logger = logging.getLogger(__name__)


class IndexBuilder:
    """Build and persist a LlamaIndex vector store index from resume PDFs."""

    def __init__(self, resume_dir: Optional[str] = None):
        self.resume_dir = resume_dir

    def build_index(self) -> VectorStoreIndex:
        """Load resumes, generate embeddings, store them in ChromaDB, and persist the index."""
        logger.info("Starting index build process")

        documents = load_resume_documents(self.resume_dir)
        if not documents:
            raise ValueError("No resume documents were loaded for indexing")

        index = chroma_store_service.create_index(documents)
        logger.info("Index build completed successfully")
        return index


index_builder = IndexBuilder()


if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    logger.info("Initializing index build from CLI...")
    try:
        index_builder.build_index()
        logger.info("CLI index build completed successfully!")
    except Exception as e:
        logger.error("CLI index build failed: %s", e, exc_info=True)
        sys.exit(1)
