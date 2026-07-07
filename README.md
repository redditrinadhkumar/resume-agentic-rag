# Resume Agentic RAG

A professional AI-powered Resume Search and Recommendation System built with LlamaIndex. This project enables recruiters and hiring teams to index multiple resume PDFs, query them using natural language, and receive context-aware answers powered by Retrieval-Augmented Generation (RAG).

## Overview

Resume Agentic RAG combines document ingestion, vector search, and large language model reasoning to make resume exploration faster and more intelligent. Instead of manually scanning large collections of resumes, users can ask questions such as:

- "Find candidates with experience in Python and machine learning"
- "Summarize the qualifications of a specific candidate"
- "Compare two resumes for a software engineering role"
- "Recommend the best candidates for a job description"

The system uses an agentic workflow to route queries to the most suitable retrieval strategy, making it suitable for recruiter workflows and candidate screening.

## Features

- Resume Search
- Resume Summary
- Resume Comparison
- Candidate Recommendation
- Metadata Filtering
- Router Query Engine

## Tech Stack

- LlamaIndex
- Google Gemini 2.5 Flash
- HuggingFace BAAI/bge-small-en-v1.5
- ChromaDB
- Streamlit

## Project Structure

```text
resume_rag/
├── app/
│   ├── config.py
│   ├── main.py
│   ├── embeddings/
│   ├── ingestion/
│   ├── llm/
│   ├── models/
│   ├── prompts/
│   ├── retriever/
│   ├── router/
│   ├── utils/
│   └── vector_store/
├── chroma_db/
├── data/
├── docs/
├── tests/
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd resume_rag
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

Set the required API keys and model settings, such as your Google Gemini API key, before running the application.

## Running the Application

Start the Streamlit app:

```bash
streamlit run app/main.py
```

If your environment uses a different entrypoint, update the command accordingly.

## Usage

Once the app is running, upload or ingest resume documents, then use the interface to:

- search resumes by skill or experience
- summarize candidate profiles
- compare candidates side by side
- receive recommendations for specific roles

## Future Improvements

Potential enhancements for the project include:

- Support for more document formats such as DOCX and TXT
- Improved ranking and relevance scoring
- User authentication and role-based access
- Better evaluation metrics for retrieval quality
- Integration with job boards and ATS systems
- Multi-language resume support

## License

This project is intended for educational and research purposes. Please review and adjust licensing terms based on your deployment and usage requirements.
