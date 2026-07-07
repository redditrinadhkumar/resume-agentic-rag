import logging
import re
import time
from pathlib import Path
from typing import List, Optional

from llama_index.core import Document
from pypdf import PdfReader

from app.config import config
from app.llm.gemini_llm import llm_service

logger = logging.getLogger(__name__)


def discover_resume_pdfs(resume_dir: Optional[str] = None) -> List[Path]:
    """Discover all PDF files recursively from the configured resume directory."""
    target_dir = Path(resume_dir or config.RESUME_DIR)
    logger.info("Configured resume directory: %s", target_dir)
    logger.info("Configured resume directory absolute path: %s", target_dir.resolve())
    logger.info("Resume directory exists: %s", target_dir.exists())

    if not target_dir.exists() or not target_dir.is_dir():
        logger.warning("Resume directory is missing or invalid: %s", target_dir)
        return []

    pdf_files = sorted(
        path for path in target_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
    )
    logger.info("Discovered %d PDF file(s) in %s", len(pdf_files), target_dir)
    for pdf_file in pdf_files:
        logger.info("Discovered resume PDF: %s", pdf_file.resolve())
    return pdf_files


def clean_fallback_name(filename_stem: str) -> str:
    """Heuristically clean and extract candidate name from filename stem."""
    if " - " in filename_stem:
        parts = filename_stem.split(" - ")
        name_part = parts[1].strip()
        # If the second part is too short or generic, use the first part
        if len(name_part) < 3 or name_part.lower() in ["resume", "rag", "profile"]:
            name_part = parts[0].strip()
    else:
        name_part = filename_stem

    # Remove generic words/suffixes case-insensitively
    words_to_remove = ["resume", "rag", "profile", "_rag", "updated", "groundtruth", "ai", "project", "present"]
    name_clean = name_part
    for word in words_to_remove:
        name_clean = re.sub(rf"\b{word}\b", "", name_clean, flags=re.IGNORECASE)

    # Clean punctuation, underscores, and extra spaces
    name_clean = name_clean.replace("_", " ").replace("-", " ")
    name_clean = re.sub(r"\s+", " ", name_clean).strip()

    # If it is empty or too short, return the original stem title-cased
    if len(name_clean) < 3:
        return filename_stem.replace("_", " ").replace("-", " ").title()

    return name_clean.title()


def extract_candidate_name(content: str, default_name: str) -> str:
    """Extract candidate's actual full name from resume content using Gemini LLM,
    with a robust regex/string heuristic fallback if the API is rate-limited or quota is exceeded.
    """
    fallback_name = clean_fallback_name(default_name)
    try:
        llm = llm_service.get_instance()
        prompt = (
            "You are an expert recruitment assistant.\n"
            "Analyze the text of the resume below and extract the candidate's actual full name (first and last name).\n"
            "Guidelines:\n"
            "- Return ONLY the extracted name (e.g. 'Krishna Kumar' or 'Pavan Kalyan') and absolutely nothing else.\n"
            "- Do not add labels like 'Name:', do not write a sentence, and do not use markdown formatting.\n"
            f"- If you cannot determine the name from the text, return '{fallback_name}' exactly.\n\n"
            f"Resume Text (first 2000 characters):\n{content[:2000]}"
        )
        response = llm.complete(prompt)
        extracted_name = response.text.strip().strip("'\"").strip()
        # Validation: check if the name is too long or contains newlines (indicating a bad output)
        if not extracted_name or len(extracted_name) > 50 or "\n" in extracted_name:
            logger.warning("Extracted name '%s' is invalid/empty, falling back to '%s'", extracted_name, fallback_name)
            return fallback_name
        logger.info("Extracted candidate name '%s' from resume content", extracted_name)
        return extracted_name
    except Exception as e:
        logger.warning("Failed to extract candidate name via LLM: %s. Falling back to heuristic: '%s'", e, fallback_name)
        return fallback_name


def load_resume_documents(resume_dir: Optional[str] = None) -> List[Document]:
    """Load every PDF from the resume directory as a single LlamaIndex document.

    Each PDF is converted into one Document without chunking. The document text is
    extracted from all pages, and the candidate name metadata is extracted via LLM.
    """

    target_dir = Path(resume_dir or config.RESUME_DIR)

    if not target_dir.exists() or not target_dir.is_dir():
        logger.warning("Resume directory does not exist or is not a directory: %s", target_dir)
        return []

    pdf_files = discover_resume_pdfs(str(target_dir))

    if not pdf_files:
        logger.warning("No PDF files found in resume directory: %s", target_dir)
        return []

    documents: List[Document] = []

    for pdf_file in pdf_files:
        try:
            reader = PdfReader(str(pdf_file))
            pages_text = []

            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text.strip())

            content = "\n\n".join(pages_text).strip()
            candidate_name = extract_candidate_name(content, default_name=pdf_file.stem)
            
            # Proactively sleep 4.5 seconds to respect the Gemini API Free Tier 15 RPM limit
            time.sleep(4.5)

            metadata = {
                "filename": pdf_file.name,
                "candidate_name": candidate_name,
                "document_type": "resume",
            }

            documents.append(
                Document(
                    text=content,
                    metadata=metadata,
                    id_=str(pdf_file),
                )
            )
        except Exception:
            logger.exception("Failed to load resume PDF: %s", pdf_file)

    logger.info(
        "Loaded %d resume document(s) from %s",
        len(documents),
        target_dir,
    )
    return documents
