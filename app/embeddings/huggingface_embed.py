import importlib.metadata
importlib.metadata.packages_distributions = lambda: {}

import logging
from typing import Optional

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app.config import config

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Singleton wrapper for Hugging Face embeddings used by LlamaIndex."""

    _instance: Optional[BaseEmbedding] = None

    @classmethod
    def get_instance(cls) -> BaseEmbedding:
        """Return a shared embedding model instance."""
        if cls._instance is None:
            logger.info(
                "Initializing Hugging Face embedding model: %s",
                config.EMBEDDING_MODEL,
            )
            cls._instance = HuggingFaceEmbedding(model_name=config.EMBEDDING_MODEL)
        return cls._instance


embedding_service = EmbeddingService()
