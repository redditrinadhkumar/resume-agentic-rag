import logging
from pathlib import Path
from typing import List, Optional

from llama_index.core import Document
from pypdf import PdfReader

from app.config import config

logger = logging.getLogger(__name__)


def load_resume_documents(resume_dir: Optional[str] = None) -> List[Document]:
    """Load every PDF from the resume directory as a single LlamaIndex document.

    Each PDF is converted into one Document without chunking. The document text is
    extracted from all pages, and the required metadata is attached.
    """

    target_dir = Path(resume_dir or config.RESUME_DIR)

    if not target_dir.exists():
        logger.warning("Resume directory does not exist: %s", target_dir)
        return []

    pdf_files = sorted(target_dir.rglob("*.pdf"))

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
            metadata = {
                "filename": pdf_file.name,
                "candidate_name": pdf_file.stem,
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
