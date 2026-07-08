import logging
import re
import time
from typing import Any, Dict, List, Optional

from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core.postprocessor import SimilarityPostprocessor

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

    def extract_potential_names(self, query: str) -> List[str]:
        """Heuristically extract name-like terms from the query."""
        # Find alphabetical words of length 3+
        words = re.findall(r'\b[a-zA-Z]{3,}\b', query)
        stopwords = {
            "what", "who", "whom", "whose", "which", "where", "when", "why", "how",
            "has", "have", "had", "does", "do", "did", "is", "are", "was", "were", "been", "be",
            "a", "an", "the", "and", "or", "but", "if", "then", "else", "than", "as", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once",
            "compare", "summarize", "recommend", "best", "experience", "skills", "certifications", "certification", "certificates", "projects", "completed", "resume", "resumes", "candidate", "candidates", "profile", "profiles", "detail", "details", "qualification", "qualifications", "education", "hobbies", "hobby", "interests", "interest", "activities", "extracurricular", "languages", "tools", "databases", "programming", "technologies", "technology", "langgraph", "python", "java", "c++", "javascript", "react", "nextjs", "streamlit", "vector", "search", "retrieval", "agentic", "gemini", "llama", "index"
        }
        potential = []
        # Check capitalized words in raw query first
        raw_capitalized = re.findall(r'\b[A-Z][a-zA-Z]*\b', query)
        for w in raw_capitalized:
            if w.lower() not in stopwords:
                potential.append(w)
                
        # Fallback to non-stopword words
        for w in words:
            wl = w.lower()
            if wl not in stopwords:
                potential.append(w)
                
        seen = set()
        unique_potential = []
        for p in potential:
            pl = p.lower()
            if pl not in seen:
                seen.add(pl)
                unique_potential.append(p.title())
        return unique_potential

    def heuristic_analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze the query to detect candidates (exact, partial, case-insensitive) and extract details."""
        query_lower = query.lower()
        available_candidates = chroma_store_service.get_all_candidates()

        # Step 1: Detect candidate names from query
        detected_candidates = []
        query_words = set(re.findall(r'\b\w+\b', query_lower))

        for candidate in available_candidates:
            cand_clean = candidate.lower().replace("_", " ").replace("-", " ")
            cand_words = [w.strip() for w in re.split(r'[\s_\-]+', candidate.lower()) if len(w.strip()) >= 3]
            
            # Exact match of the full clean name
            if cand_clean in query_lower:
                detected_candidates.append(candidate)
                continue
                
            # Partial match (any significant word of the candidate name in query)
            match_found = False
            for word in cand_words:
                word_pattern = r'\b' + re.escape(word) + r'\b'
                if re.search(word_pattern, query_lower):
                    match_found = True
                    break
            if match_found:
                detected_candidates.append(candidate)

        detected_candidates = sorted(list(set(detected_candidates)))

        # Step 2: Extract other potential names mentioned in query but not found in DB
        potential_names = self.extract_potential_names(query)
        unresolved_names = []
        for p_name in potential_names:
            p_name_lower = p_name.lower()
            matched_any = False
            for cand in detected_candidates:
                if p_name_lower in cand.lower():
                    matched_any = True
                    break
            if not matched_any:
                unresolved_names.append(p_name)

        is_general = len(detected_candidates) == 0

        return {
            "candidate_names": detected_candidates,
            "unresolved_names": unresolved_names,
            "is_general_query": is_general
        }

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze the query locally using heuristics so Gemini is reserved for the final answer."""
        return self.heuristic_analyze_query(query)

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
        detected_candidates = analysis.get("candidate_names", [])
        unresolved_names = analysis.get("unresolved_names", [])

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
        retrieved_nodes = []
        retrieval_details = []

        if not is_general:
            # Candidate specific query: retrieve full resumes for detected candidates
            for candidate in detected_candidates:
                filters = MetadataFilters(filters=[MetadataFilter(key="candidate_name", value=candidate)])
                retriever = chroma_store_service.get_retriever(filters=filters, similarity_top_k=1)
                nodes = retriever.retrieve(query)
                for node in nodes:
                    if node.node.metadata.get("candidate_name") == candidate:
                        retrieved_nodes.append(node)
        else:
            # General query: retrieve top K nodes and filter using SimilarityPostprocessor
            retriever = chroma_store_service.get_retriever(similarity_top_k=config.TOP_K)
            nodes = retriever.retrieve(query)
            
            # Apply SimilarityPostprocessor
            processor = SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_THRESHOLD)
            try:
                processed_nodes = processor.postprocess_nodes(nodes)
            except Exception as e:
                logger.warning("Error during similarity postprocessing: %s", e)
                processed_nodes = nodes
            
            retrieved_nodes = processed_nodes

        # Deduplicate retrieved nodes by filename/candidate name to ensure no duplicates
        unique_nodes = []
        seen_candidates = set()
        for node in retrieved_nodes:
            cand = node.node.metadata.get("candidate_name", node.node.id_)
            if cand not in seen_candidates:
                seen_candidates.add(cand)
                unique_nodes.append(node)

        # Build context blocks and details for debug visualization
        context_blocks = []
        for node in unique_nodes:
            candidate = node.node.metadata.get("candidate_name", "Unknown")
            score = round(float(getattr(node, "score", 1.0) or 1.0), 4)
            retrieval_details.append({
                "candidate": candidate,
                "score": score,
                "preview": node.node.get_content()[:300].replace("\n", " "),
            })
            
            # Context construction: ensure complete, non-truncated resume is included
            context_blocks.append(
                f"Candidate: {candidate}\n"
                f"Resume Content:\n"
                f"{node.node.get_content()}"
            )

        context_str = "\n\n=========================================\n\n".join(context_blocks)
        retrieval_time = time.perf_counter() - retrieval_start

        # If unresolved candidates exist (e.g. Rahul requested but not in DB), note it for the LLM
        unresolved_note = ""
        if unresolved_names:
            unresolved_note = (
                f"Note: The user query requested info about candidates: {', '.join(unresolved_names)}. "
                f"However, no resumes were found in the database matching these candidates. "
                f"Please inform the user that these resumes were not found and only answer for the available candidates.\n\n"
            )

        if not context_str.strip():
            # If no resumes matched the similarity threshold or name filter
            available_str = ", ".join(available_candidates)
            answer = "No relevant candidate resumes matching your query criteria were found."
            if not is_general:
                answer = f"I couldn't find a matching candidate in my records. Available candidates are: {available_str}"
            return {
                "answer": answer,
                "analysis": {
                    **analysis,
                    "resolved_names": detected_candidates,
                    "context_retrieved": "[None]",
                    "retrieval_time": round(retrieval_time, 3),
                    "gemini_time": 0.0,
                    "total_time": round(time.perf_counter() - start_time, 3),
                    "retrieval_details": [],
                },
                "status": "candidate_not_found" if not is_general else "no_relevant_results",
            }

        # Construct exact prompt for Gemini - ONLY final answer generation, exactly ONE API call
        final_prompt = (
            "You are a professional HR and recruitment assistant.\n"
            "Answer the user's query using ONLY the provided resume context below. "
            "Adhere strictly to the context and do not make up facts. "
            "If the context doesn't contain the answer, say that it is not specified in the resume.\n\n"
            f"{unresolved_note}"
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
                    "resolved_names": detected_candidates,
                    "context_retrieved": context_str,
                    "retrieval_time": round(retrieval_time, 3),
                    "gemini_time": round(llm_time, 3),
                    "total_time": round(total_time, 3),
                    "retrieval_details": retrieval_details,
                    "prompt": final_prompt,
                },
                "status": "success",
            }
        except Exception as e:
            logger.warning("Failed to generate final LLM response: %s.", e)
            llm_time = time.perf_counter() - llm_start
            total_time = time.perf_counter() - start_time
            return {
                "answer": f"An error occurred while generating the answer via Gemini: {str(e)}",
                "analysis": {
                    **analysis,
                    "resolved_names": detected_candidates,
                    "context_retrieved": context_str,
                    "retrieval_time": round(retrieval_time, 3),
                    "gemini_time": round(llm_time, 3),
                    "total_time": round(total_time, 3),
                    "retrieval_details": retrieval_details,
                    "prompt": final_prompt,
                },
                "status": "llm_error",
            }


query_router = QueryRouter()
