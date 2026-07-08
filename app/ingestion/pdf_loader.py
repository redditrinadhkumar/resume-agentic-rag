import logging
import re
import time
from pathlib import Path
from typing import List, Optional

from llama_index.core import Document
from pypdf import PdfReader

from app.config import config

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

    # Remove roll numbers / academic IDs like '21H51A6740-' at the beginning of the name
    name_part = re.sub(r'^[a-zA-Z0-9]{8,15}[-_]', '', name_part)
    name_part = re.sub(r'\b[a-zA-Z0-9]{8,15}\b', '', name_part)

    # Remove degree info and years like B.Tech-CSD(2021-25) or (2021-2025)
    name_part = re.sub(r'\bB\.?Tech\b.*$', '', name_part, flags=re.IGNORECASE)
    name_part = re.sub(r'\b[0-9]{4}-[0-9]{2,4}\b', '', name_part)
    name_part = re.sub(r'\b[0-9]{4}\b', '', name_part)

    # Remove file copy suffixes like (1), (2), etc.
    name_part = re.sub(r'\(\d+\)', '', name_part)

    # Remove generic words/suffixes case-insensitively
    words_to_remove = ["resume", "rag", "profile", "_rag", "updated", "groundtruth", "ai", "project", "present", "sample", "main"]
    name_clean = name_part
    for word in words_to_remove:
        name_clean = re.sub(rf"\b{word}\b", "", name_clean, flags=re.IGNORECASE)

    # Clean punctuation, underscores, hyphens, and extra spaces
    name_clean = name_clean.replace("_", " ").replace("-", " ")
    name_clean = re.sub(r"\s+", " ", name_clean).strip()

    # If it is empty or too short, return the original stem title-cased
    if len(name_clean) < 3:
        return filename_stem.replace("_", " ").replace("-", " ").title()

    return name_clean.title()


def extract_candidate_name(content: str, default_name: str) -> str:
    """Extract candidate's actual full name from resume content without Gemini LLM."""
    candidate_name = clean_fallback_name(default_name)
    logger.info("Extracted candidate name '%s' from filename stem '%s'", candidate_name, default_name)
    return candidate_name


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
