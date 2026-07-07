import json
import logging
from typing import Dict, Any, List, Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

from app.llm.gemini_llm import llm_service
from app.vector_store.chroma_store import chroma_store_service

logger = logging.getLogger(__name__)


class QueryRouter:
    """Routes and processes user queries regarding candidate resumes."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = llm_service.get_instance()
        return self._llm

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze the query using LLM to extract names, sections, and check if it is general."""
        analysis_prompt = (
            "You are an expert recruitment AI query analyzer. "
            "Your job is to parse the user's natural language query and extract candidate names, "
            "the requested section or topic of interest, and classify if the query is general.\n\n"
            "Classification Rules:\n"
            "1. candidate_names: Extract a list of specific candidate names mentioned in the query. Example: ['Krishna', 'Pavan Kalyan']. If no candidate is named, return an empty list [].\n"
            "2. section_requested: Identify the specific section or topic of interest. Choose one of: 'skills', 'hobbies', 'experience', 'education', 'summary', or 'all' (if asking for general info about a person).\n"
            "3. is_general_query: Set to true if the query is a general search, list request, recommendation, or comparison that DOES NOT explicitly specify candidate names (e.g., 'Who knows Python?', 'Recommend candidates with machine learning experience', 'List all resumes'). Set to false if specific candidate names are mentioned (e.g. 'what are Krishna's skills?', 'compare Krishna and Pavan's hobbies').\n\n"
            "Response Schema (JSON format ONLY):\n"
            "{\n"
            "  \"candidate_names\": [\"Name1\", \"Name2\"],\n"
            "  \"section_requested\": \"skills\" | \"hobbies\" | \"experience\" | \"education\" | \"summary\" | \"all\",\n"
            "  \"is_general_query\": true | false\n"
            "}\n\n"
            f"Query: \"{query}\"\n\n"
            "Return ONLY the raw JSON object. Do not include markdown code blocks (```json) or any explanation."
        )

        try:
            response = self.llm.complete(analysis_prompt)
            text = response.text.strip()
            
            # Strip markdown formatting if the model wraps it in backticks
            if text.startswith("```"):
                lines = text.split("\n")
                if lines[0].startswith("```json") or lines[0].startswith("```"):
                    text = "\n".join(lines[1:-1])
            
            data = json.loads(text.strip())
            return {
                "candidate_names": data.get("candidate_names", []),
                "section_requested": data.get("section_requested", "all"),
                "is_general_query": data.get("is_general_query", False),
            }
        except Exception as e:
            logger.warning("Failed to parse query analysis: %s. Using heuristic fallback.", e)
            return {
                "candidate_names": [],
                "section_requested": "all",
                "is_general_query": True,
            }

    def resolve_names(self, extracted_names: List[str], available_candidates: List[str]) -> List[str]:
        """Resolve extracted names to the exact candidate names present in the database."""
        resolved = []
        for name in extracted_names:
            name_clean = name.strip()
            if not name_clean:
                continue

            # 1. Exact case-insensitive match
            name_lower = name_clean.lower()
            found = False
            for avail in available_candidates:
                avail_lower = avail.lower()
                if name_lower == avail_lower:
                    resolved.append(avail)
                    found = True
                    break
            if found:
                continue

            # 2. Substring match
            for avail in available_candidates:
                avail_lower = avail.lower()
                if name_lower in avail_lower or avail_lower in name_lower:
                    resolved.append(avail)
                    found = True
                    break
            if found:
                continue

            # 3. LLM-based fallback resolution if there are candidates
            if available_candidates:
                resolution_prompt = (
                    f"Given the list of candidate resumes indexed: {available_candidates}\n"
                    f"Determine if any matches the query name: '{name_clean}'.\n"
                    "Return ONLY the exact matched name from the list. If there is no match, return 'None'.\n"
                    "Do not include any explanation or markdown."
                )
                try:
                    response = self.llm.complete(resolution_prompt)
                    resolved_name = response.text.strip().strip("'\"").strip()
                    if resolved_name in available_candidates:
                        resolved.append(resolved_name)
                except Exception:
                    logger.warning("LLM name resolution failed for name: %s", name_clean)

        return list(set(resolved))

    def extract_section(self, resume_text: str, section: str) -> str:
        """Extract a specific section from the resume content using the LLM."""
        extraction_prompt = (
            f"You are a recruitment assistant. Your job is to extract ONLY the '{section}' section from the resume text provided below.\n"
            "Guidelines:\n"
            f"- If the '{section}' section exists (or a synonym like 'technical summary' for skills or 'interests' for hobbies), extract all of its details.\n"
            "- If the section is not found, extract any text from the resume most relevant to it.\n"
            "- Return ONLY the extracted content of that section. Do not add headers, introductory text, conversational remarks, or summary notes.\n"
            "- If there is absolutely no information related to it, return 'Information not specified in the resume.'\n\n"
            f"Resume Text:\n{resume_text}"
        )
        try:
            response = self.llm.complete(extraction_prompt)
            return response.text.strip()
        except Exception as e:
            logger.exception("Failed to extract section '%s' from resume", section)
            return "Error extracting section content."

    def process_query(self, query: str) -> Dict[str, Any]:
        """Main processing pipeline for handling RAG queries."""
        # 1. Get all candidates currently indexed
        available_candidates = chroma_store_service.get_all_candidates()
        
        if not available_candidates:
            return {
                "answer": "No resumes have been indexed yet. Please upload or index resumes using the sidebar first.",
                "analysis": None,
                "status": "empty_db"
            }

        # 2. Analyze query structure
        analysis = self.analyze_query(query)
        logger.info("Query analysis result: %s", analysis)

        is_general = analysis.get("is_general_query", False)
        extracted_names = analysis.get("candidate_names", [])
        section = analysis.get("section_requested", "all")

        # 3. Refuse general unnamed queries
        if is_general:
            return {
                "answer": "I can only answer questions about specific candidates. Please specify the candidate name(s) in your query.",
                "analysis": analysis,
                "status": "refused_general"
            }

        # 4. Refuse queries with no names detected
        if not extracted_names:
            return {
                "answer": "I couldn't identify any candidate name in your query. Please ask about a specific candidate (e.g., 'What are Krishna's skills?').",
                "analysis": analysis,
                "status": "no_candidate_detected"
            }

        # 5. Resolve candidate names
        resolved_names = self.resolve_names(extracted_names, available_candidates)
        
        # If any of the requested names could not be resolved
        unresolved_names = [n for n in extracted_names if not any(n.lower() in rn.lower() or rn.lower() in n.lower() for rn in resolved_names)]
        if unresolved_names:
            available_str = ", ".join(available_candidates)
            return {
                "answer": f"I couldn't find a candidate matching '{', '.join(unresolved_names)}' in my records. Available candidates: {available_str}",
                "analysis": analysis,
                "status": "candidate_not_found"
            }

        # 6. Retrieve and extract sections
        try:
            index = chroma_store_service.load_index()
        except Exception as e:
            logger.exception("Failed to load vector index")
            return {
                "answer": "Error loading the vector index from ChromaDB.",
                "analysis": analysis,
                "status": "index_load_error"
            }

        context_blocks = []
        for candidate in resolved_names:
            # Create a metadata filter for the candidate
            filters = MetadataFilters(
                filters=[MetadataFilter(key="candidate_name", value=candidate)]
            )
            # Retrieve the document nodes (should be exactly 1 or small number since they are not split)
            retriever = index.as_retriever(filters=filters, similarity_top_k=10)
            nodes = retriever.retrieve(query)
            
            if not nodes:
                context_blocks.append(f"Candidate: {candidate}\nResume Text: [Not found in vector store]")
                continue

            full_resume_text = "\n\n".join([node.node.get_content() for node in nodes])
            
            # Extract section or use the entire resume
            if section != "all":
                extracted_context = self.extract_section(full_resume_text, section)
                context_blocks.append(f"Candidate: {candidate}\nExtracted '{section.capitalize()}' Section:\n{extracted_context}")
            else:
                context_blocks.append(f"Candidate: {candidate}\nResume Text:\n{full_resume_text}")

        # 7. Generate Final Response
        context_str = "\n\n---\n\n".join(context_blocks)
        
        final_prompt = (
            "You are a professional HR and recruitment assistant.\n"
            "Answer the user's query using ONLY the provided resume context below. "
            "Adhere strictly to the context and do not make up facts. "
            "If the context doesn't contain the answer, say that it is not specified in the resume.\n\n"
            f"Context:\n{context_str}\n\n"
            f"User Query: {query}\n\n"
            "Response:"
        )

        try:
            final_response = self.llm.complete(final_prompt)
            return {
                "answer": final_response.text.strip(),
                "analysis": {
                    **analysis,
                    "resolved_names": resolved_names,
                    "context_retrieved": context_str
                },
                "status": "success"
            }
        except Exception as e:
            logger.exception("Failed to generate final response")
            return {
                "answer": "Error generating response from the LLM.",
                "analysis": analysis,
                "status": "generation_error"
            }


query_router = QueryRouter()
