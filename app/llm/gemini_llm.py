import logging
from typing import Optional

from llama_index.llms.gemini import Gemini
from llama_index.core.llms import LLM

from app.config import config

logger = logging.getLogger(__name__)


class LLMService:
    """Singleton wrapper for Google Gemini LLM client."""

    _instance: Optional[LLM] = None

    @classmethod
    def get_instance(cls) -> LLM:
        """Return a shared LLM client instance."""
        if cls._instance is None:
            # Ensure configuration is valid before initializing
            config.validate()
            logger.info("Initializing Google Gemini LLM: models/gemini-1.5-flash")
            cls._instance = Gemini(
                model="models/gemini-1.5-flash",
                api_key=config.GEMINI_API_KEY,
            )
        return cls._instance


llm_service = LLMService()
