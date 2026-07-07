import os
import sys
import logging
from pathlib import Path
import streamlit as st

# Add project root to sys.path to allow imports starting with 'app.'
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

from app.config import config
from app.ingestion.index_builder import index_builder
from app.ingestion.pdf_loader import discover_resume_pdfs
from app.router.query_router import query_router
from app.vector_store.chroma_store import chroma_store_service

# Page Setup
st.set_page_config(
    page_title="Resume Agentic RAG Dashboard",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Vanilla CSS)
st.markdown("""
<style>
    /* Gradient Background for Header */
    .main-title {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(90deg, #4F46E5 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.1rem;
    }
    
    .subtitle {
        font-family: 'Inter', sans-serif;
        color: #6B7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Info Cards */
    .metric-card {
        background-color: #F3F4F6;
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }

    /* Candidate Badges */
    .candidate-badge {
        display: inline-block;
        background-color: #EEF2F6;
        color: #1E3A8A;
        font-weight: 500;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        border-radius: 9999px;
        border: 1px solid #DBEAFE;
        font-size: 0.85rem;
    }

    /* Logs & Process Step Styling */
    .process-step {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# Main Title Layout
st.markdown('<h1 class="main-title">Resume Agentic RAG</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Candidate Search & Filtering System (Gemini & LlamaIndex)</p>', unsafe_allow_html=True)

# Sidebar Design
with st.sidebar:
    st.image("https://img.icons8.com/clouds/100/resume.png", width=70)
    st.markdown("### Ingestion & Storage")
    st.write(f"📂 **Resume Dir:** `{config.RESUME_DIR}`")
    st.write(f"💾 **ChromaDB Dir:** `{config.CHROMA_DB_DIR}`")

    # Ingestion Trigger
    if st.button("🔄 Index Resume PDFs", type="primary", use_container_width=True):
        resume_path = Path(config.RESUME_DIR)
        logger.info("Configured resume directory: %s", resume_path)
        logger.info("Configured resume directory absolute path: %s", resume_path.resolve())
        logger.info("Resume directory exists: %s", resume_path.exists())

        if not resume_path.exists() or not resume_path.is_dir():
            resume_path.mkdir(parents=True, exist_ok=True)
            st.error(
                f"Resume directory was not found or is invalid: {resume_path}. "
                "Please create the folder and place your PDF resumes there before indexing."
            )
            logger.warning("Resume directory missing or invalid: %s", resume_path)
            st.stop()

        pdf_files = discover_resume_pdfs(str(resume_path))
        pdf_count = len(pdf_files)
        logger.info("Resume index button detected %d PDF file(s)", pdf_count)

        if pdf_count == 0:
            st.warning(
                f"No PDF files were found in `{resume_path}`. "
                "Please add resumes inside this folder or one of its subfolders and try again."
            )
        else:
            with st.spinner("Processing resumes & generating embeddings..."):
                try:
                    index_builder.build_index()
                    st.success(f"Successfully indexed {pdf_count} resume(s)!")
                except Exception as e:
                    logger.exception("Error building index")
                    st.error(f"Error building index: {str(e)}")

    st.markdown("---")
    st.markdown("### Indexed Candidates")
    
    # Fetch and list indexed candidates
    try:
        candidates = chroma_store_service.get_all_candidates()
        if candidates:
            st.write(f"Found **{len(candidates)}** candidate(s) in database:")
            for cand in candidates:
                st.markdown(f'<span class="candidate-badge">👤 {cand}</span>', unsafe_allow_html=True)
        else:
            st.info("No candidates indexed yet. Please run indexing first.")
    except Exception as e:
        st.error(f"Could not load candidates: {str(e)}")

# Initialize session state for messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display Agentic Process steps if they exist in metadata
        if msg.get("metadata") and msg["metadata"].get("analysis"):
            analysis = msg["metadata"]["analysis"]
            with st.expander("🔍 Show Agentic Steps & Analysis"):
                st.markdown("**1. Query Understanding:**")
                st.write(f"- **Extracted Names:** `{analysis.get('candidate_names', [])}`")
                st.write(f"- **Resolved DB Names:** `{analysis.get('resolved_names', [])}`")
                st.write(f"- **Requested Section:** `{analysis.get('section_requested', 'all').capitalize()}`")
                st.write(f"- **Is General Query?** `{analysis.get('is_general_query', False)}`")
                
                if analysis.get("context_retrieved"):
                    st.markdown("**2. Retrieved Section Context passed to LLM:**")
                    st.code(analysis["context_retrieved"], language="markdown")

# Chat input
if user_query := st.chat_input("Ask about a candidate's skills, experience, or hobbies..."):
    # Render user query
    with st.chat_message("user"):
        st.markdown(user_query)
    
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing query & searching resumes..."):
            try:
                # Set API key in environment to ensure safety
                if config.GEMINI_API_KEY:
                    os.environ["GEMINI_API_KEY"] = config.GEMINI_API_KEY
                
                result = query_router.process_query(user_query)
                answer = result["answer"]
                analysis = result.get("analysis")
                status = result.get("status")
                
                st.markdown(answer)

                # Show agentic process visualization in chat
                if status == "success" and analysis:
                    with st.expander("🔍 Show Agentic Steps & Analysis"):
                        st.markdown("**1. Query Understanding:**")
                        st.write(f"- **Extracted Names:** `{analysis.get('candidate_names', [])}`")
                        st.write(f"- **Resolved DB Names:** `{analysis.get('resolved_names', [])}`")
                        st.write(f"- **Requested Section:** `{analysis.get('section_requested', 'all').capitalize()}`")
                        st.write(f"- **Is General Query?** `{analysis.get('is_general_query', False)}`")
                        
                        if analysis.get("context_retrieved"):
                            st.markdown("**2. Retrieved Section Context passed to LLM:**")
                            st.code(analysis["context_retrieved"], language="markdown")

                        if config.DEBUG_MODE:
                            st.markdown("**3. Debug Metrics:**")
                            st.write(f"- **Retrieval Time:** `{analysis.get('retrieval_time', 'n/a')}`s")
                            st.write(f"- **Gemini Time:** `{analysis.get('gemini_time', 'n/a')}`s")
                            st.write(f"- **Total Latency:** `{analysis.get('total_time', 'n/a')}`s")

                            if analysis.get("retrieval_details"):
                                st.markdown("**4. Retrieved Resume Candidates:**")
                                for item in analysis["retrieval_details"]:
                                    st.write(f"- **{item.get('candidate')}** (score: {item.get('score')})")
                                    st.caption(item.get("preview", ""))

                # Store response in session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "metadata": {"analysis": analysis}
                })

            except Exception as e:
                logger.exception("Error during chat generation")
                error_msg = f"An error occurred while generating the answer: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
