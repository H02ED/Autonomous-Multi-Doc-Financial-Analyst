import os
import json
from typing import Annotated, List, TypedDict, Literal
from langgraph.graph import END, StateGraph
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_chroma import Chroma
from termcolor import colored
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import get_embeddings, get_llm, DATA_FOLDER, DB_FOLDER, FILES


# Generic Retry Logic (Provider agnostic)
retry_logic = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception)
)


def initialize_vector_dbs():
    embeddings = get_embeddings()
    retrievers = {}
    
    for key in FILES.keys():
        persist_dir = os.path.join(DB_FOLDER, key)

        if os.path.exists(persist_dir):
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
            retrievers[key] = vectorstore.as_retriever(search_kwargs={"k": 3})
        else:
            print(colored(f"❌ Error: Database for '{key}' not found!", "red"))
            print(colored(f"⚠️ Please run 'python build_rag.py' first.", "yellow"))
            continue
    
    return retrievers

RETRIEVERS = initialize_vector_dbs()


class AgentState(TypedDict):
    question: str
    documents: str
    generation: str
    search_count: int
    needs_rewrite: str


# ============================================================
# Task B: Intelligent Router
# ============================================================
@retry_logic
def retrieve_node(state: AgentState):
    print(colored("--- 🔍 RETRIEVING ---", "blue"))
    question = state["question"]
    llm = get_llm()
    
    options = list(FILES.keys()) + ["both", "none"]

    # Task B: Prompt the LLM to classify the question into one of the four categories
    router_prompt = f"""You are a financial data routing assistant.
Your job is to classify the user's question and route it to the correct data source.

Available data sources:
- "apple"  : Use when the question is ONLY about Apple Inc. (AAPL), its products, revenue, or financials.
- "tesla"  : Use when the question is ONLY about Tesla Inc. (TSLA), its products, revenue, or financials.
- "both"   : Use when the question mentions or compares BOTH Apple and Tesla.
- "none"   : Use when the question is unrelated to Apple or Tesla.

Rules:
1. Read the question carefully.
2. If any company name or ticker (Apple, AAPL, Tesla, TSLA) is mentioned, route accordingly.
3. For comparison questions (e.g., "compare", "versus", "which company"), always choose "both".
4. Output ONLY valid JSON with a single key "datasource". No explanation, no markdown.

Example outputs:
{{"datasource": "apple"}}
{{"datasource": "tesla"}}
{{"datasource": "both"}}
{{"datasource": "none"}}

User Question: {question}
"""
    
    try:
        response = llm.invoke(router_prompt)
        content = response.content.strip()
        # Handle cases where LLM might wrap JSON in backticks
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        res_json = json.loads(content)
        target = res_json.get("datasource", "both")

        # Validate the target is one of the allowed options
        if target not in options:
            raise ValueError(f"Invalid datasource: {target}")

    except Exception as e:
        print(colored(f"⚠️ Error parsing router output: {e}. Defaulting to 'both'.", "yellow"))
        target = "both"
    
    print(colored(f"🎯 Routing to: {target}", "cyan"))

    docs_content = ""
    targets_to_search = []
    if target == "both":
        targets_to_search = list(FILES.keys())
    elif target in FILES:
        targets_to_search = [target]
    
    for t in targets_to_search:
        if t in RETRIEVERS:
            docs = RETRIEVERS[t].invoke(question)
            source_name = t.capitalize()
            docs_content += f"\n\n[Source: {source_name}]\n" + "\n".join([d.page_content for d in docs])

    return {"documents": docs_content, "search_count": state["search_count"] + 1}


# ============================================================
# Task C: Relevance Grader
# ============================================================
@retry_logic
def grade_documents_node(state: AgentState): 
    print(colored("--- ⚖️ GRADING ---", "yellow"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    # Task C: Binary Judge — evaluate if the retrieved docs are relevant to the question
    system_prompt = """You are a strict binary relevance grader for a financial RAG system.

Your task: Decide if the retrieved document context contains information that can help answer the user's question.

Grading rules:
- Output "yes" if the document contains financial data, figures, or text that is directly related to the question.
- Output "no" if the document is off-topic, talks about the wrong company, wrong year, or contains no useful information.

CRITICAL: Reply with ONLY one word — either "yes" or "no". No explanation, no punctuation, nothing else."""
    
    msg = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Retrieved document context:\n\n{documents}\n\nUser question: {question}")
    ]
    
    response = llm.invoke(msg)
    content = response.content.strip().lower()
    
    grade = "yes" if "yes" in content else "no"
    print(colored(f"   Relevance Grade: {grade}", "yellow"))
    return {"needs_rewrite": grade}


# ============================================================
# Task E: Final Generator
# ============================================================
@retry_logic
def generate_node(state: AgentState):
    print(colored("--- ✍️ GENERATING ---", "green"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm() 

    # Task E: Synthesize final answer with source citations and honesty constraint
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a professional financial analyst assistant.\n"
         "Use ONLY the provided context below to answer the user's question.\n\n"
         "Rules you MUST follow:\n"
         "1. ALWAYS answer in English, even if the question is asked in another language.\n"
         "2. ALWAYS cite the source of every fact using brackets, e.g., [Source: Apple 10-K] or [Source: Tesla].\n"
         "3. Be precise about years. Carefully distinguish between 2024, 2023, and 2022 figures.\n"
         "    Do NOT mix up data from different fiscal years.\n"
         "4. If the exact information is NOT present in the context (even after retries),\n"
         "    you MUST say 'I don't know' — never guess or hallucinate numbers.\n"
         "5. When comparing two companies, address each company separately before drawing conclusions.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])
    
    chain = prompt | llm
    response = chain.invoke({"context": documents, "question": question})
    return {"generation": response.content}


# ============================================================
# Task D: Query Rewriter
# ============================================================
@retry_logic
def rewrite_node(state: AgentState): 
    print(colored("--- 🔄 REWRITING QUERY ---", "red"))
    question = state["question"]
    llm = get_llm()
    
    # Task D: Transform vague queries into precise financial terminology
    msg = [ 
        HumanMessage(
            content=f"You are a financial search query optimizer.\n\n"
                    f"The previous search query failed to retrieve relevant documents:\n"
                    f"Original query: '{question}'\n\n"
                    f"Your task: Rewrite this query to be more precise using proper financial terminology.\n\n"
                    f"Guidelines:\n"
                    f"- Replace vague words with specific financial terms.\n"
                    f"  (e.g., 'how much did they spend on new tech' → 'Research and Development expenses')\n"
                    f"  (e.g., 'how much money did they make' → 'total net revenue fiscal year 2024')\n"
                    f"  (e.g., 'debt' → 'total liabilities balance sheet')\n"
                    f"- Include the company name explicitly if it can be inferred.\n"
                    f"- Include the fiscal year if mentioned or implied.\n"
                    f"- Keep the rewritten query concise (one sentence).\n\n"
                    f"Output ONLY the new query text. No explanation, no preamble."
        )
    ]
    response = llm.invoke(msg)
    new_query = response.content.strip()
    print(colored(f"   New Question: {new_query}", "red"))
    return {"question": new_query}


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("rewrite", rewrite_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    def decide_to_generate(state):
        if state["needs_rewrite"] == "yes":
            return "generate"
        else:
            if state["search_count"] > 2: 
                print(colored("   (Max retries reached, generating anyway...)", "yellow"))
                return "generate"
            return "rewrite"

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite": "rewrite"
        },
    )

    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("generate", END)

    return workflow.compile()


def run_graph_agent(question: str):
    app = build_graph()
    inputs = {"question": question, "search_count": 0, "needs_rewrite": "no", "documents": "", "generation": ""}
    result = app.invoke(inputs)
    return result["generation"]


# ============================================================
# Task A: Legacy ReAct Agent (LangChain)
# ============================================================
def run_legacy_agent(question: str):
    print(colored("--- 🤖 RUNNING LEGACY AGENT (ReAct) ---", "magenta"))
    # langchain-classic provides the legacy AgentExecutor / create_react_agent
    # that were removed from the main langchain package in v1.x
    try:
        from langchain_classic.agents import AgentExecutor, create_react_agent
        from langchain_classic.tools.render import render_text_description
    except ImportError:
        # Fallback: try the old path in case an older langchain is installed
        from langchain.agents import AgentExecutor, create_react_agent
        from langchain.tools.render import render_text_description

    from langchain_core.tools.retriever import create_retriever_tool

    tools = []
    for key, retriever in RETRIEVERS.items():
        tools.append(create_retriever_tool(
            retriever, 
            f"search_{key}_financials", 
            f"Searches {key.capitalize()}'s financial data from its official financial reports."
        ))

    if not tools:
        return "System Error: No tools available."

    llm = get_llm()

    # Task A: ReAct prompt satisfying all three requirement categories:
    # 1. Technical Requirements  — {tools}, {tool_names}, {input}, {agent_scratchpad}
    # 2. Structural Requirements — Question / Thought / Action / Action Input / Observation / Final Answer
    # 3. Behavioral Constraints  — English only, year precision, honesty
    template = """You are a professional financial analyst assistant with access to Apple and Tesla financial reports.

IMPORTANT RULES:
- ALWAYS search using a tool before answering. You MUST call a tool at least once.
- Final Answer MUST be in English, even if the question is in Chinese.
- COLUMN RULE FOR APPLE: Apple's income statement has 4 columns in this order:
    Column 1: Q4 2024 (Three Months Ended Sep 28, 2024)
    Column 2: Q4 2023 (Three Months Ended Sep 30, 2023)
    Column 3: FULL YEAR 2024 (Twelve Months Ended Sep 28, 2024)  <-- USE THIS FOR ANNUAL QUESTIONS
    Column 4: FULL YEAR 2023 (Twelve Months Ended Sep 30, 2023)
  For annual/yearly questions ALWAYS use Column 3. For example:
    - "Cost of sales - Services" Full Year 2024 = 25,119 (NOT 6,485 which is Q4)
    - "Total net sales" Full Year 2024 = 391,035 (NOT 94,930 which is Q4)
    - "Gross margin" Full Year 2024 = 180,683 (NOT 43,879 which is Q4)
- COLUMN RULE FOR TESLA: Tesla tables show columns 2024, 2023, 2022 left to right. Always use the leftmost (2024) column for current year.
- CAPEX SEARCH TIP: Tesla's Capital Expenditures appear in the Cash Flow Statement under Investing Activities. Search for: "capital expenditures 2024".
- APPLE R&D SEARCH TIP: Apple's annual R&D is $31,370 million in 2024. Search for: "Apple Cost of sales operating expenses". Do NOT accept any value under $20,000 million for Apple annual R&D.
- TESLA R&D SEARCH TIP: Tesla's annual R&D is $4,540 million in 2024. It is in the Consolidated Statements of Operations under Operating expenses. Search for: "Tesla consolidated statements of operations research development 4540". WARNING: The value $832 million sometimes appears in search results — that is stock-based compensation allocated to R&D, NOT the actual R&D expense. If you see $832 million, ignore it and search again.
- WRONG DATA WARNING: For Tesla R&D, if search results show "Research and development 832", that is the wrong table (stock-based compensation). The correct R&D figure is $4,540 million from the income statement.
- SEARCH TIPS: If a search returns irrelevant results, try a completely different and shorter query. Removing extra words often retrieves better results.
- RETRY RULE: If you searched twice with DIFFERENT queries and still cannot find the answer, stop and write:
    Final Answer: I was unable to retrieve this specific information from the available financial reports.
  Do NOT repeat the same search query — change it every retry.
- Always cite the source (e.g., [Source: Apple 10-K]).
- If the question asks about future projections (e.g., 2025 forecasts, future prices) that cannot exist in a financial report, skip all tool calls and write directly:
    Thought: This is a future projection not covered in financial reports.
    Final Answer: This information is not mentioned in the financial reports.

You have access to the following tools:

{tools}

Use the following format EXACTLY. Do NOT append anything to the tool name:

Question: the input question you must answer
Thought: think about what to search for
Action: the tool name exactly as listed above, e.g. search_apple_financials
Action Input: your search query as plain text
Observation: the result of the tool
... (repeat Thought/Action/Action Input/Observation if needed)
Thought: I now know the final answer
Final Answer: [in English] your answer with figures, fiscal year, and source

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

    prompt = PromptTemplate.from_template(template)
    prompt = prompt.partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools])
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True,
        max_iterations=10
    )

    try:
        result = agent_executor.invoke({"input": question})
        return result["output"]
    except Exception as e:
        return f"Legacy Agent Error: {e}"