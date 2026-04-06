# Autonomous Multi-Doc Financial Analyst


# 🛠️ Prerequisites
* Python 3.11 (Strict requirement) 
* Google Cloud API Key or other LLM Key, I use OpenAI


# ⚙️ Environment Setup
### 1. Virtual Environment Setup
# Create virtual environment
python -m venv venv

# Activate environment
venv\Scripts\activate


### 2. Install Dependencies
`pip install -r requirements.txt`


### 3. Environment Variables (.env)
Rename the file `.env_example` to `.env` in the root directory and add the API_KEY

# 📂 File Descriptions
* **data/:** Folder containing the raw PDF financial reports
* **langgraph_agent.py:** [MAIN WORKSPACE] It contains the logic for:
  * PDF Ingestion: `initialize_vector_dbs()`
  * Graph Nodes: `retrieve_node`, `grade_documents_node`, `generate_node`, `rewrite_node`.
  *  Legacy Agent: `run_legacy_agent` (The baseline for comparison).
* **evaluator.py:** The benchmark testing script. It runs a suite of test cases (Apple Revenue, Tesla R&D, Comparison, Traps) and uses "LLM-as-a-Judge" to score the agent (Pass/Fail).
* **config.py:** Configuration file that handles API key loading and initializes the LLM and Embedding models.

# 📝 Implementation Tasks
All tasks are implemented in `langgraph_agent.py`:
- **Task A** — ReAct prompt template for the LangChain legacy agent
- **Task B** — Router: classifies questions into `apple`, `tesla`, `both`, or `none`
- **Task C** — Grader: binary relevance judge for retrieved documents
- **Task D** — Rewriter: refines failed queries using financial terminology
- **Task E** — Generator: synthesizes answers in English with source citations

# 🚀 Execution Order
* Step1: `python build_rag.py`: Before running any agents, ingest the PDFs and convert them into vector embeddings. 
* Step2: `python evaluator.py`: Once the database is ready, run the evaluator to benchmark the agent.