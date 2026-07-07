import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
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
        self._index: Optional[VectorStoreIndex] = None
        self._candidate_names: Optional[List[str]] = None
        self._retriever_cache: Dict[tuple, Any] = {}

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
        """Create a VectorStoreIndex from a list of documents and cache it for reuse."""
        vector_store = self.get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embedding_service.get_instance(),
            show_progress=False,
            transformations=[],  # Override default chunking, keeping each document as exactly one chunk
        )
        self._index = index
        self._candidate_names = sorted(
            {
                doc.metadata.get("candidate_name")
                for doc in documents
                if doc.metadata.get("candidate_name")
            }
        )
        self._retriever_cache.clear()
        logger.info("Created Chroma vector store index for %d document(s)", len(documents))
        return index

    def load_index(self, documents=None) -> VectorStoreIndex:
        """Load an existing index from Chroma storage, reusing the cached instance when available."""
        if self._index is not None and documents is None:
            return self._index

        vector_store = self.get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        if documents is not None:
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=embedding_service.get_instance(),
                show_progress=False,
            )
            self._index = index
            logger.info("Loaded Chroma index with %d document(s)", len(documents))
            return index

        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embedding_service.get_instance(),
        )
        self._index = index
        logger.info("Loaded existing Chroma vector store index")
        return index

    def get_retriever(self, filters=None, similarity_top_k: Optional[int] = None):
        """Return a cached retriever for the current index and filter combination."""
        if self._index is None:
            self.load_index()

        top_k = similarity_top_k or config.TOP_K
        filter_key = ()
        if filters is not None:
            filter_key = tuple(
                (getattr(item, "key", None), getattr(item, "value", None), getattr(item, "operator", None))
                for item in getattr(filters, "filters", [])
            )
        cache_key = (filter_key, top_k)
        if cache_key not in self._retriever_cache:
            self._retriever_cache[cache_key] = self._index.as_retriever(
                filters=filters,
                similarity_top_k=top_k,
            )
        return self._retriever_cache[cache_key]

    def get_all_candidates(self) -> list[str]:
        """Fetch all unique candidate names stored in the ChromaDB collection, reusing cached values."""
        if self._candidate_names is not None:
            return self._candidate_names

        try:
            vector_store = self.get_vector_store()
            if hasattr(vector_store, "_collection") and vector_store._collection is not None:
                results = vector_store._collection.get(include=["metadatas"])
                if results and "metadatas" in results:
                    candidate_names = {
                        meta["candidate_name"]
                        for meta in results["metadatas"]
                        if meta and "candidate_name" in meta
                    }
                    self._candidate_names = sorted(candidate_names)
                    return self._candidate_names
            self._candidate_names = []
            return self._candidate_names
        except Exception as e:
            logger.warning("Failed to fetch candidate list from ChromaDB: %s", e)
            self._candidate_names = []
            return self._candidate_names


chroma_store_service = ChromaVectorStoreService()
