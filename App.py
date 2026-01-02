
import streamlit as st
import requests
import re
import os

# --- SAFE IMPORTS ---
try:
    from langchain.chains import create_history_aware_retriever, create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain
except ImportError:
    from langchain.chains.history_aware_retriever import create_history_aware_retriever
    from langchain.chains.retrieval import create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- CONFIGURATION ---
st.set_page_config(page_title="DocuChat RAG", layout="wide")
st.title("📄 RAG-AI Chatbot  ")

# CSS
st.markdown("""
<style>
    .stChatMessage {border-radius: 10px; padding: 10px;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Google Gemini API Key", type="password")
    gdoc_url = st.text_input("Public Google Doc URL")
    st.info("Ingestion: Local CPU\nChat: Gemini Pro")
    if st.button("Reset Chat"):
        st.session_state.chat_history = []
        st.session_state.vectorstore = None
        st.rerun()

def load_google_doc(url):
    try:
        match = re.search(r"/d/([a-zA-Z0-9-_]+)", url)
        if not match: return None, "Invalid Google Doc URL."
        doc_id = match.group(1)
        export_url = f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
        response = requests.get(export_url)
        return (response.text, None) if response.status_code == 200 else (None, f"Error: {response.status_code}")
    except Exception as e: return None, str(e)

def get_rag_chain(text, api_key):
    # 1. Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.create_documents([text])
    
    # 2. Embeddings (LOCAL - HuggingFace)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 3. LLM (CHANGED TO GEMINI-PRO FOR STABILITY)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", 
        google_api_key=api_key, 
        temperature=0.3
    )
    
    # 4. Chains
    history_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given history and input, formulate a standalone question."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_retriever = create_history_aware_retriever(llm, retriever, history_prompt)
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using context. If unknown, say 'I don't know'. Cite sources.\n\nContext:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    doc_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_retriever, doc_chain)

if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "rag_chain" not in st.session_state: st.session_state.rag_chain = None

if api_key and gdoc_url:
    if st.button("Ingest Document"):
        with st.spinner("Processing..."):
            text, err = load_google_doc(gdoc_url)
            if err: st.error(err)
            else:
                try:
                    st.session_state.rag_chain = get_rag_chain(text, api_key)
                    st.success("Ready to chat!")
                except Exception as e: st.error(f"Error: {e}")

if st.session_state.rag_chain:
    for msg in st.session_state.chat_history:
        st.chat_message(msg.type).write(msg.content)
    user_input = st.chat_input("Ask a question...")
    if user_input:
        st.chat_message("human").write(user_input)
        response = st.session_state.rag_chain.invoke({
            "input": user_input, 
            "chat_history": st.session_state.chat_history
        })
        st.chat_message("ai").write(response["answer"])
        st.session_state.chat_history.extend([HumanMessage(content=user_input), AIMessage(content=response["answer"])])

elif not api_key:
    st.info(" Please enter your Google Gemini API Key to begin.")