
import os
import re
import streamlit as st
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(
    page_title="LexAgent AI",
    page_icon="⚖️",
    layout="wide"
)

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1A3A5C; }
    .sub-header { font-size: 1rem; color: #5D6D7E; margin-bottom: 2rem; }
    .source-box {
        background-color: #EAF0FB;
        border-left: 4px solid #1A3A5C;
        padding: 10px; border-radius: 4px;
        margin-top: 10px; font-size: 0.85rem;
    }
    .iteration-box {
        background-color: #FEF9E7;
        border-left: 4px solid #F39C12;
        padding: 10px; border-radius: 4px;
        margin-top: 10px; font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">LexAgent AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Agentic RAG Legal Research Assistant — US Supreme Court Oral Arguments</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### LLM Provider")
    provider = st.selectbox(
        "Select LLM Provider",
        ["Groq (Free & Fast)", "OpenAI", "Ollama (Local)"]
    )
    if provider == "Groq (Free & Fast)":
        st.success("Using Groq — Llama 3.3 70B")
    elif provider == "OpenAI":
        openai_key = st.text_input("Enter OpenAI API Key", type="password")
        st.info("Using OpenAI — GPT-4o")
    elif provider == "Ollama (Local)":
        st.info("Using Ollama — runs locally, no API key needed")

    st.markdown("---")
    st.markdown("### Agent Settings")
    max_iterations = st.slider("Max search iterations", 1, 5, 3)
    quality_threshold = st.slider("Quality threshold", 5, 10, 7)

    st.markdown("---")
    st.markdown("### Suggested Questions")
    questions = [
        "What arguments were made about Second Amendment gun rights?",
        "What did justices say about abortion and privacy rights?",
        "What arguments were made about immigration and due process?",
        "What did justices say about voting rights?",
        "What arguments were made about freedom of religion?",
        "What did justices discuss about police and search and seizure?"
    ]
    for q in questions:
        if st.button(q, use_container_width=True):
            st.session_state.suggested = q

    st.markdown("---")
    st.markdown("### About")
    st.markdown("LexAgent AI uses Agentic RAG to autonomously search, evaluate and refine answers from 190 real US Supreme Court oral argument transcripts.")
    st.markdown("**Stack:** LangChain · FAISS · Llama 3.3 70B · HuggingFace")

def get_llm(provider):
    if provider == "Groq (Free & Fast)":
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            groq_api_key=st.secrets["GROQ_API_KEY"]
        )
    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o", temperature=0.1, openai_api_key=openai_key)
    elif provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama
        return ChatOllama(model="llama3", temperature=0.1)

@st.cache_resource
def build_pipeline():
    df = pd.read_csv("https://raw.githubusercontent.com/taniajasrotia401/lexagent-ai/main/dataset.csv")

    case_documents = df.groupby("case").agg({
        "text": lambda x: "\n".join(x),
        "speaker": lambda x: ", ".join(x.unique())
    }).reset_index()

    case_sample = case_documents.head(150)
    documents = []
    for _, row in case_sample.iterrows():
        documents.append(Document(
            page_content=row["text"],
            metadata={
                "case": row["case"],
                "speakers": row["speaker"][:200],
                "source": "US Supreme Court Oral Arguments"
            }
        ))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    return retriever

def format_docs(docs):
    return "\n\n---\n\n".join([
        f"[Case {doc.metadata['case']} | {doc.metadata['source']}]\n{doc.page_content}"
        for doc in docs
    ])

def build_chains(provider):
    llm = get_llm(provider)

    legal_prompt = ChatPromptTemplate.from_template("""
You are LexAgent AI, an expert legal research assistant specializing in US Supreme Court cases.
Use the context below from real Supreme Court oral arguments to answer the question.
Always cite the case number when referencing specific arguments.
Be precise and use proper legal terminology.

Context from Supreme Court oral arguments:
{context}

Question: {question}

Legal Analysis:""")

    eval_prompt = ChatPromptTemplate.from_template("""
You are evaluating the quality of a legal research answer.
Score the answer from 1-10 based on relevance, case references, legal precision and completeness.

Question: {question}
Answer: {answer}

Respond with ONLY a number from 1 to 10. Nothing else.""")

    refine_prompt = ChatPromptTemplate.from_template("""
A legal research query did not return a satisfactory answer.
Generate a better more specific search query to find relevant Supreme Court case information.

Original question: {question}
Poor answer received: {answer}

Generate ONLY the refined search query. Nothing else.""")

    legal_chain = legal_prompt | llm | StrOutputParser()
    eval_chain = eval_prompt | llm | StrOutputParser()
    refine_chain = refine_prompt | llm | StrOutputParser()
    return legal_chain, eval_chain, refine_chain

def lexagent_search(question, retriever, legal_chain, eval_chain, refine_chain, max_iterations, quality_threshold):
    current_query = question
    iteration = 0
    best_answer = ""
    best_score = 0
    best_docs = []
    search_history = []

    while iteration < max_iterations:
        iteration += 1
        relevant_docs = retriever.invoke(current_query)
        context = format_docs(relevant_docs)
        answer = legal_chain.invoke({"context": context, "question": question})

        score_str = eval_chain.invoke({"question": question, "answer": answer})
        try:
            score = int("".join(filter(str.isdigit, score_str.strip()[:2])))
        except:
            score = 5

        search_history.append({
            "iteration": iteration,
            "query": current_query[:80] + "..." if len(current_query) > 80 else current_query,
            "score": score
        })

        if score > best_score:
            best_score = score
            best_answer = answer
            best_docs = relevant_docs

        if score >= quality_threshold:
            break

        if iteration < max_iterations:
            current_query = refine_chain.invoke({"question": question, "answer": answer})

    sources = list(set([f"Case {doc.metadata['case']}" for doc in best_docs]))
    return best_answer, sources, search_history, best_score

# Check provider readiness
if provider == "OpenAI" and not openai_key:
    st.warning("Please enter your OpenAI API key in the sidebar.")
    st.stop()

with st.spinner("Loading Supreme Court transcripts and building pipeline... (takes 3-4 mins on first load)"):
    retriever = build_pipeline()
    legal_chain, eval_chain, refine_chain = build_chains(provider)

st.success("LexAgent AI is ready. Ask any legal question about US Supreme Court cases.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            st.markdown('<div class="source-box">Sources: ' + " | ".join(msg["sources"]) + '</div>', unsafe_allow_html=True)
        if "history" in msg:
            history_text = " -> ".join([f"Iteration {h['iteration']}: Score {h['score']}/10" for h in msg["history"]])
            st.markdown('<div class="iteration-box">Search history: ' + history_text + '</div>', unsafe_allow_html=True)

default_input = st.session_state.pop("suggested", "")
question = st.chat_input("Ask anything about US Supreme Court cases...")

if not question and default_input:
    question = default_input

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Agent is researching... (may take 30-60 seconds)"):
            answer, sources, search_history, final_score = lexagent_search(
                question, retriever, legal_chain, eval_chain, refine_chain,
                max_iterations, quality_threshold
            )

        st.markdown(answer)
        history_text = " -> ".join([f"Iteration {h['iteration']}: Score {h['score']}/10" for h in search_history])
        st.markdown('<div class="iteration-box">Search history: ' + history_text + f" | Final score: {final_score}/10" + '</div>', unsafe_allow_html=True)
        st.markdown('<div class="source-box">Sources: ' + " | ".join(sources) + '</div>', unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "history": search_history
    })
