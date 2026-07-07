import logging
from pathlib import Path
from typing import Optional

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.vector_stores.types import VectorStore
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import config
from app.embeddings.huggingface_embed import embedding_service

logger = logging.getLogger(__name__)


class ChromaVectorStoreService:
    """Service for creating and loading LlamaIndex vector stores with ChromaDB."""

    def __init__(self, persist_dir: Optional[str] = None, collection_name: str = "resume_collection"):
        self.persist_dir = Path(persist_dir or config.CHROMA_DB_DIR)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._vector_store: Optional[VectorStore] = None

    def get_vector_store(self) -> VectorStore:
        """Initialize and return a Chroma vector store."""
        if self._vector_store is None:
            logger.info(
                "Initializing Chroma persistent client at %s with collection %s",
                self.persist_dir,
                self.collection_name,
            )
            chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
            chroma_collection = chroma_client.get_or_create_collection(name=self.collection_name)
            
            self._vector_store = ChromaVectorStore(
                chroma_collection=chroma_collection
            )
        return self._vector_store

    def create_index(self, documents) -> VectorStoreIndex:
        """Create a VectorStoreIndex from a list of documents."""
        vector_store = self.get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embedding_service.get_instance(),
            show_progress=False,
            transformations=[],  # Override default chunking, keeping each document as exactly one chunk
        )
        logger.info("Created Chroma vector store index for %d document(s)", len(documents))
        return index

    def load_index(self, documents=None) -> VectorStoreIndex:
        """Load an existing index from Chroma storage."""
        vector_store = self.get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        if documents is not None:
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=embedding_service.get_instance(),
                show_progress=False,
            )
            logger.info("Loaded Chroma index with %d document(s)", len(documents))
            return index

        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embedding_service.get_instance(),
        )
        logger.info("Loaded existing Chroma vector store index")
        return index

    def get_all_candidates(self) -> list[str]:
        """Fetch all unique candidate names stored in the ChromaDB collection."""
        try:
            vector_store = self.get_vector_store()
            if hasattr(vector_store, "_collection") and vector_store._collection is not None:
                # Retrieve only metadata to get the stored candidate names
                results = vector_store._collection.get(include=["metadatas"])
                if results and "metadatas" in results:
                    candidate_names = set()
                    for meta in results["metadatas"]:
                        if meta and "candidate_name" in meta:
                            candidate_names.add(meta["candidate_name"])
                    return sorted(list(candidate_names))
            return []
        except Exception as e:
            logger.warning("Failed to fetch candidate list from ChromaDB: %s", e)
            return []


chroma_store_service = ChromaVectorStoreService()
