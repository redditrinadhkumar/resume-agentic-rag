import logging
import time
from typing import Optional, Any

from llama_index.llms.gemini import Gemini
from llama_index.core.llms import LLM

from app.config import config

logger = logging.getLogger(__name__)


class RetryingGemini(Gemini):
    """Subclass of LlamaIndex Gemini that retries on ResourceExhausted (429) errors."""

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                # Add a small base delay between sequential completions to prevent hitting limits in loops
                if attempt == 0:
                    time.sleep(0.5)
                return super().complete(*args, **kwargs)
            except Exception as e:
                err_msg = str(e).lower()
                is_daily_limit = "generaterequestsperday" in err_msg or "daily" in err_msg or "perday" in err_msg
                is_rate_limit = "429" in err_msg or "resource_exhausted" in err_msg or "quota" in err_msg
                
                if is_daily_limit:
                    logger.warning("Daily Gemini API quota limit reached. Failing fast for fallback.")
                    raise e
                
                if is_rate_limit and attempt < max_retries - 1:
                    sleep_time = 65.0  # Free tier quota bucket resets minute-by-minute
                    logger.warning(
                        "Gemini API Rate limit hit (429/ResourceExhausted). Retrying in %.1f seconds... (Attempt %d/%d)",
                        sleep_time,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(sleep_time)
                else:
                    raise e

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                if attempt == 0:
                    time.sleep(0.5)
                return super().chat(*args, **kwargs)
            except Exception as e:
                err_msg = str(e).lower()
                is_daily_limit = "generaterequestsperday" in err_msg or "daily" in err_msg or "perday" in err_msg
                is_rate_limit = "429" in err_msg or "resource_exhausted" in err_msg or "quota" in err_msg
                
                if is_daily_limit:
                    logger.warning("Daily Gemini API quota limit reached. Failing fast.")
                    raise e
                
                if is_rate_limit and attempt < max_retries - 1:
                    sleep_time = 65.0
                    logger.warning(
                        "Gemini API Rate limit hit (429/ResourceExhausted). Retrying in %.1f seconds... (Attempt %d/%d)",
                        sleep_time,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(sleep_time)
                else:
                    raise e


class LLMService:
    """Singleton wrapper for Google Gemini LLM client with retry mechanics."""

    _instance: Optional[LLM] = None

    @classmethod
    def get_instance(cls) -> LLM:
        """Return a shared LLM client instance."""
        if cls._instance is None:
            # Ensure configuration is valid before initializing
            config.validate()
            logger.info("Initializing Google Gemini LLM: models/gemini-2.5-flash with retry handler")
            cls._instance = RetryingGemini(
                model="models/gemini-2.5-flash",
                api_key=config.GEMINI_API_KEY,
            )
        return cls._instance


llm_service = LLMService()
