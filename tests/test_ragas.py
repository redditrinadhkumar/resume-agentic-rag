import importlib.metadata
importlib.metadata.packages_distributions = lambda: {}

import os
import sys
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

# Monkey patch missing langchain_community.chat_models.vertexai module in ragas dependencies
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Patch Gemini to pop 'n' from kwargs since google.generativeai does not accept it
from llama_index.llms.gemini import Gemini
original_complete = Gemini.complete
original_chat = Gemini.chat
original_acomplete = Gemini.acomplete
original_achat = Gemini.achat

def clean_kwargs(kwargs):
    for key in ["n", "temperature", "max_tokens", "stop", "top_p", "top_k", "frequency_penalty", "presence_penalty", "logit_bias"]:
        kwargs.pop(key, None)

def patched_complete(self, *args, **kwargs):
    clean_kwargs(kwargs)
    return original_complete(self, *args, **kwargs)

def patched_chat(self, *args, **kwargs):
    clean_kwargs(kwargs)
    return original_chat(self, *args, **kwargs)

def patched_acomplete(self, *args, **kwargs):
    clean_kwargs(kwargs)
    return original_acomplete(self, *args, **kwargs)

def patched_achat(self, *args, **kwargs):
    clean_kwargs(kwargs)
    return original_achat(self, *args, **kwargs)

Gemini.complete = patched_complete
Gemini.chat = patched_chat
Gemini.acomplete = patched_acomplete
Gemini.achat = patched_achat

from app.config import config
from app.router.query_router import query_router
from app.vector_store.chroma_store import chroma_store_service

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ragas_eval")

# Configure APIs
if config.GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = config.GEMINI_API_KEY
    os.environ["OPENAI_API_KEY"] = "dummy-key-to-bypass-checks"

def run_evaluation():
    logger.info("Loading index from ChromaDB...")
    try:
        chroma_store_service.load_index()
    except Exception as e:
        logger.error("Failed to load Chroma index: %s", e)
        return

    # Check if index has candidates
    available_candidates = chroma_store_service.get_all_candidates()
    logger.info("Available candidates in database: %s", available_candidates)

    # Test queries
    test_queries = [
        {
            "query": "Summarize Trinadh's resume",
            "ground_truth": "Trinadh Kumar Reddi is a Senior AI Engineer with experience in Python, building agentic RAG pipelines using LlamaIndex, vector search, and AI applications."
        },
        {
            "query": "What are Trinadh's certifications?",
            "ground_truth": "Trinadh Kumar Reddi holds multiple certifications, including being a certified LlamaIndex Developer, AWS Cloud Practitioner, or similar tech credentials."
        },
        {
            "query": "What projects has Trinadh completed?",
            "ground_truth": "Trinadh has completed multiple projects including Resume Agentic RAG using LlamaIndex and Streamlit, LLM-based recruiter helpers, and hybrid vector store setups."
        },
        {
            "query": "Compare Trinadh and Rahul",
            "ground_truth": "Trinadh Kumar Reddi is an experienced AI/RAG developer. Rahul's resume was not found in the database, so a direct profile comparison cannot be completed."
        },
        {
            "query": "Who has LangGraph experience?",
            "ground_truth": "Trinadh Kumar Reddi has experience with LangGraph, agentic frameworks, and AI workflows."
        },
        {
            "query": "Recommend the best AI Engineer",
            "ground_truth": "Trinadh Kumar Reddi is the recommended candidate for AI Engineering due to his specialization in LlamaIndex, RAG pipelines, and LLM application development."
        }
    ]

    # Collect predictions
    data = []
    print("\n--- Running Queries & Gathering Context ---\n")
    for q_item in test_queries:
        query = q_item["query"]
        gt = q_item["ground_truth"]
        
        print(f"Query: {query}")
        result = query_router.process_query(query)
        answer = result["answer"]
        analysis = result.get("analysis", {})
        
        context_retrieved = analysis.get("context_retrieved", "")
        contexts = [context_retrieved] if context_retrieved else ["No context retrieved"]
        
        print(f"Answer: {answer}\n")
        
        data.append({
            "question": query,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": gt
        })
        
    print("\n--- Running Ragas Evaluation ---\n")
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
        from ragas.llms import LlamaIndexLLMWrapper
        from ragas.run_config import RunConfig
        from app.llm.gemini_llm import llm_service
        from app.embeddings.huggingface_embed import embedding_service
        
        # Free HuggingFaceEmbedding to save RAM before Ragas loads
        embedding_service._instance = None
        import gc
        gc.collect()

        from langchain_core.embeddings import Embeddings
        import google.generativeai as genai
        
        class RagasGeminiEmbeddings(Embeddings):
            def __init__(self):
                genai.configure(api_key=config.GEMINI_API_KEY)
                
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                embeddings = []
                for text in texts:
                    res = genai.embed_content(model='models/gemini-embedding-001', content=text)
                    embeddings.append(res['embedding'])
                return embeddings
                
            def embed_query(self, text: str) -> list[float]:
                res = genai.embed_content(model='models/gemini-embedding-001', content=text)
                return res['embedding']
        
        # Configure LLM/Embeddings for Ragas
        ragas_llm = LlamaIndexLLMWrapper(llm_service.get_instance())
        ragas_embed = RagasGeminiEmbeddings()
        
        metrics = [faithfulness, answer_relevancy, context_recall, context_precision]
        for m in metrics:
            m.llm = ragas_llm
            if hasattr(m, "embeddings"):
                m.embeddings = ragas_embed
                
        dataset_dict = {
            "question": [d["question"] for d in data],
            "answer": [d["answer"] for d in data],
            "contexts": [d["contexts"] for d in data],
            "ground_truth": [d["ground_truth"] for d in data]
        }
        dataset = Dataset.from_dict(dataset_dict)
        
        # Limit max_workers to 1 to run sequentially and avoid rate limits on free-tier Gemini API
        run_config = RunConfig(
            timeout=180,
            max_retries=10,
            max_wait=60,
            max_workers=1,
            exception_handling='raise'
        )
        
        eval_result = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=run_config
        )
        
        print("\n=== RAGAS Evaluation Results ===")
        print(eval_result)
        
        # Save evaluation output
        out_path = Path(__file__).resolve().parent / "ragas_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(eval_result, f, indent=4, default=str)
        print(f"\nSaved RAGAS results to: {out_path}")
        
    except Exception as e:
        logger.exception("Failed to run RAGAS evaluation: %s", e)

if __name__ == "__main__":
    run_evaluation()
