import os
import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma

# Compatibility layer routing for LangChain 1.0+ namespace layout
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

# 1. Page Configuration
st.set_page_config(page_title="Local Context-Aware Chatbot", page_icon="🦙", layout="wide")
st.title("🦙 Local Context-Aware RAG Chatbot")
st.subheader("Running 100% locally with Qwen3.5:2b and Ollama")

# Automatically verify or build the local data directory
if not os.path.exists("data"):
    os.makedirs("data")

# 2. Initialize Vector Database (Cached to prevent rebuilding on every rerun)
@st.cache_resource(show_spinner="Processing local documents and generating embeddings...")
def initialize_vector_store():
    # Uses text loader to read the text knowledge base files from data folder
    loader = DirectoryLoader("data", glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    if not documents:
        st.error("No text documents found in the 'data' folder. Please add your text files and refresh.")
        st.stop()
        
    # Split text into manageable chunks optimized for a local 2B model
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=120)
    splits = text_splitter.split_documents(documents)
    
    # FIXED: Uses a dedicated open-source local embedding model
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Store chunks in a local in-memory Chroma DB
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# Render helper note if the data directory is completely empty
if not os.listdir("data"):
    st.info("📂 The 'data' folder is empty! Please place your text documents (.txt) inside the 'data/' directory of your project folder to start.")
    st.stop()

retriever = initialize_vector_store()

# 3. Initialize Local LLM (Using your qwen3.5:2b model for generation)
llm = ChatOllama(model="qwen3.5:2b", temperature=0.3)

# 4. Set Up Conversational RAG Prompts & Chains
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

# QA Prompt optimized for a lightweight local 2B model
system_prompt = (
    "You are a helpful assistant. Use the following pieces of context to answer the question. "
    "If you do not know the answer based on the context, say that you do not know. "
    "Be direct, clear, and keep your answer short.\n\n"
    "Context:\n{context}"
)
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

# Combine historical context tracking with the question answering chain
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# 5. Manage Conversational Memory with Streamlit Session State
msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("Hello! I have indexed your local documents. Ask me anything about them!")

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    lambda session_id: msgs,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# 6. Render Chat UI
for msg in msgs.messages:
    st.chat_message(msg.type).write(msg.content)

if user_input := st.chat_input("Ask a question about your documents..."):
    st.chat_message("human").write(user_input)
    
    with st.chat_message("ai"):
        with st.spinner("Analyzing local documents..."):
            config = {"configurable": {"session_id": "local_session"}}
            response = conversational_rag_chain.invoke({"input": user_input}, config)
            st.write(response["answer"])
