import logging
import re
import time
from typing import Any, Dict, List, Optional

from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

from app.config import config
from app.llm.gemini_llm import llm_service
from app.vector_store.chroma_store import chroma_store_service

logger = logging.getLogger(__name__)


class QueryRouter:
    """Local-first query router for resume retrieval and final answer generation."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = llm_service.get_instance()
        return self._llm

    def heuristic_analyze_query(self, query: str) -> Dict[str, Any]:
        """A robust, non-LLM regex/substring fallback to parse queries if Gemini API is quota-blocked."""
        query_lower = query.lower()
        available_candidates = chroma_store_service.get_all_candidates()

        # 1. Try to find if any indexed candidates are mentioned in the query
        detected_candidates = []
        for candidate in available_candidates:
            # Check for full name, first name, or last name
            cand_words = [w.strip() for w in candidate.lower().replace("_", " ").replace("-", " ").split() if len(w.strip()) > 2]
            
            # Check if full name is in query
            candidate_clean = candidate.lower().replace("_", " ").replace("-", " ")
            if candidate_clean in query_lower:
                detected_candidates.append(candidate)
            else:
                # Check if first/last name words are mentioned
                for word in cand_words:
                    if word in query_lower:
                        detected_candidates.append(candidate)
                        break

        # Deduplicate
        detected_candidates = list(set(detected_candidates))

        # 2. Extract section
        section = "all"
        sections_map = {
            "skills": ["skills", "skill", "technologies", "technology", "languages", "tools", "databases", "programming"],
            "hobbies": ["hobbies", "hobby", "interests", "interest", "activities", "extracurricular"],
            "experience": ["experience", "work", "job", "projects", "project", "career", "employment", "history"],
            "education": ["education", "qualification", "qualifications", "degree", "college", "university", "school", "academics"],
            "summary": ["summary", "about", "profile", "objective", "certifications", "certification", "certificates"],
        }
        
        for sec, keywords in sections_map.items():
            for kw in keywords:
                if kw in query_lower:
                    section = sec
                    break
            if section != "all":
                break

        # 3. Determine if it is a general query (no candidates matched)
        is_general = len(detected_candidates) == 0

        return {
            "candidate_names": detected_candidates,
            "section_requested": section,
            "is_general_query": is_general
        }

    def heuristic_extract_section(self, resume_text: str, section: str) -> str:
        """Heuristically extract a section from resume text when Gemini LLM is rate-limited."""
        lines = resume_text.split("\n")
        section_lower = section.lower()

        # Define keywords that mark the start of the section
        section_headers = {
            "skills": ["skills", "technical skills", "technologies", "core competencies", "skills & tools", "programming languages"],
            "hobbies": ["hobbies", "interests", "extracurricular", "hobbies & interests", "personal interests"],
            "experience": ["experience", "work experience", "professional experience", "employment history", "work history", "projects"],
            "education": ["education", "academic qualification", "qualifications", "academic profile", "academic background"],
            "summary": ["summary", "profile", "professional summary", "career objective", "objective", "certifications", "certification", "licenses"],
        }

        keywords = section_headers.get(section_lower, [section_lower])
        
        # Find where the section starts
        start_idx = -1
        matched_header = ""
        for i, line in enumerate(lines):
            line_clean = line.strip().lower().rstrip(":")
            # Check if the line exactly matches or starts with one of our section keywords
            for kw in keywords:
                if line_clean == kw or line_clean.startswith(kw + " ") or line_clean.endswith(" " + kw):
                    start_idx = i
                    matched_header = line
                    break
            if start_idx != -1:
                break

        if start_idx == -1:
            # If not found, look for fuzzy substring matches in lines
            for i, line in enumerate(lines):
                line_clean = line.strip().lower()
                for kw in keywords:
                    if kw in line_clean and len(line_clean) < 30:
                        start_idx = i
                        matched_header = line
                        break
                if start_idx != -1:
                    break

        if start_idx == -1:
            # Return a slice of the resume as a fallback
            return resume_text[:800] + "\n... [Remaining text truncated]"

        # Extract lines until we see another major section header
        extracted_lines = [matched_header]
        all_headers = []
        for headers_list in section_headers.values():
            all_headers.extend(headers_list)

        for line in lines[start_idx + 1:]:
            line_clean = line.strip().lower().rstrip(":")
            
            # Check if this line looks like a different section header
            is_next_header = False
            if line.isupper() and len(line.strip()) < 30 and len(line.strip()) > 3:
                is_next_header = True
            else:
                for header in all_headers:
                    if line_clean == header or line_clean.startswith(header + " ") or (line_clean in all_headers and len(line_clean) < 25):
                        is_next_header = True
                        break
            
            if is_next_header:
                break
            extracted_lines.append(line)

        return "\n".join(extracted_lines).strip()

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze the query locally using heuristics so Gemini is reserved for the final answer."""
        return self.heuristic_analyze_query(query)

    def resolve_names(self, extracted_names: List[str], available_candidates: List[str]) -> List[str]:
        """Resolve extracted names to the exact candidate names present in the database using local matching."""
        resolved: List[str] = []
        for name in extracted_names:
            name_clean = name.strip()
            if not name_clean:
                continue

            name_lower = name_clean.lower()
            for avail in available_candidates:
                avail_lower = avail.lower()
                if name_lower == avail_lower or name_lower in avail_lower or avail_lower in name_lower:
                    resolved.append(avail)
                    break

        return list(dict.fromkeys(resolved))

    def extract_section(self, resume_text: str, section: str) -> str:
        """Extract a specific section from the resume content locally using heuristics."""
        return self.heuristic_extract_section(resume_text, section)

    def process_query(self, query: str) -> Dict[str, Any]:
        """Run the local-first retrieval pipeline and call Gemini only for the final answer."""
        start_time = time.perf_counter()
        available_candidates = chroma_store_service.get_all_candidates()

        if not available_candidates:
            return {
                "answer": "No resumes have been indexed yet. Please upload or index resumes using the sidebar first.",
                "analysis": None,
                "status": "empty_db",
            }

        analysis = self.analyze_query(query)
        logger.info("Query analysis result: %s", analysis)

        is_general = analysis.get("is_general_query", False)
        extracted_names = analysis.get("candidate_names", [])
        section = analysis.get("section_requested", "all")

        if is_general:
            return {
                "answer": "I can only answer questions about specific candidates. Please specify the candidate name(s) in your query.",
                "analysis": analysis,
                "status": "refused_general",
            }

        if not extracted_names:
            return {
                "answer": "I couldn't identify any candidate name in your query. Please ask about a specific candidate (e.g., 'What are Krishna's skills?').",
                "analysis": analysis,
                "status": "no_candidate_detected",
            }

        resolved_names = self.resolve_names(extracted_names, available_candidates)
        if not resolved_names:
            available_str = ", ".join(available_candidates)
            return {
                "answer": f"I couldn't find a candidate matching your request in my records. Available candidates: {available_str}",
                "analysis": analysis,
                "status": "candidate_not_found",
            }

        try:
            index = chroma_store_service.load_index()
        except Exception as e:
            logger.exception("Failed to load vector index")
            return {
                "answer": "Error loading the vector index from ChromaDB.",
                "analysis": analysis,
                "status": "index_load_error",
            }

        retrieval_start = time.perf_counter()
        context_blocks: List[str] = []
        retrieval_details: List[Dict[str, Any]] = []
        for candidate in resolved_names:
            filters = MetadataFilters(filters=[MetadataFilter(key="candidate_name", value=candidate)])
            retriever = chroma_store_service.get_retriever(filters=filters, similarity_top_k=config.TOP_K)
            nodes = retriever.retrieve(query)

            if not nodes:
                context_blocks.append(f"Candidate: {candidate}\nResume Text: [Not found in vector store]")
                continue

            for node in nodes:
                retrieval_details.append(
                    {
                        "candidate": candidate,
                        "score": round(float(getattr(node, "score", 0.0) or 0.0), 4),
                        "preview": node.node.get_content()[:300].replace("\n", " "),
                    }
                )

            full_resume_text = "\n\n".join(node.node.get_content() for node in nodes)
            if section != "all":
                extracted_context = self.extract_section(full_resume_text, section)
                context_blocks.append(f"Candidate: {candidate}\nExtracted '{section.capitalize()}' Section:\n{extracted_context}")
            else:
                context_blocks.append(f"Candidate: {candidate}\nResume Text:\n{full_resume_text}")

        context_str = "\n\n---\n\n".join(context_blocks)
        if not context_str.strip():
            return {
                "answer": "No relevant resumes were found.",
                "analysis": {**analysis, "resolved_names": resolved_names},
                "status": "no_relevant_results",
            }

        if config.DEBUG_MODE:
            logger.info("Debug retrieval info | candidate=%s | section=%s | context_length=%d", resolved_names, section, len(context_str))

        final_prompt = (
            "You are a professional HR and recruitment assistant.\n"
            "Answer the user's query using ONLY the provided resume context below. "
            "Adhere strictly to the context and do not make up facts. "
            "If the context doesn't contain the answer, say that it is not specified in the resume.\n\n"
            f"Context:\n{context_str}\n\n"
            f"User Query: {query}\n\n"
            "Response:"
        )

        llm_start = time.perf_counter()
        try:
            final_response = self.llm.complete(final_prompt)
            llm_time = time.perf_counter() - llm_start
            total_time = time.perf_counter() - start_time
            logger.info("Gemini response time: %.3fs | total response time: %.3fs", llm_time, total_time)
            return {
                "answer": final_response.text.strip(),
                "analysis": {
                    **analysis,
                    "resolved_names": resolved_names,
                    "context_retrieved": context_str,
                    "retrieval_time": round(time.perf_counter() - retrieval_start, 3),
                    "gemini_time": round(llm_time, 3),
                    "total_time": round(total_time, 3),
                    "retrieval_details": retrieval_details,
                },
                "status": "success",
            }
        except Exception as e:
            logger.warning("Failed to generate final LLM response: %s. Using heuristic fallback.", e)
            llm_time = time.perf_counter() - llm_start
            total_time = time.perf_counter() - start_time
            return {
                "answer": f"### Heuristic Extraction\n\n{context_str}",
                "analysis": {
                    **analysis,
                    "resolved_names": resolved_names,
                    "context_retrieved": context_str,
                    "retrieval_time": round(time.perf_counter() - retrieval_start, 3),
                    "gemini_time": round(llm_time, 3),
                    "total_time": round(total_time, 3),
                    "retrieval_details": retrieval_details,
                },
                "status": "success_fallback",
            }


query_router = QueryRouter()
