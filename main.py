import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import tempfile

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_key" not in st.session_state:
    st.session_state.api_key = None

# Initialize LLM
@st.cache_resource
def get_llm(api_key):
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
        streaming=True,
        convert_system_message_to_human=True,
        google_api_key=api_key
    )

# Initialize embeddings
@st.cache_resource
def get_embeddings(api_key):
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)

# Load and process documents
def load_documents(uploaded_files):
    """Load and process uploaded documents"""
    documents = []
    
    for uploaded_file in uploaded_files:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load based on file type
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(tmp_path)
            elif uploaded_file.name.endswith('.txt'):
                loader = TextLoader(tmp_path)
            else:
                st.warning(f"Unsupported file type: {uploaded_file.name}")
                continue
            
            docs = loader.load()
            documents.extend(docs)
        
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
    
    return documents

# Create vector store
def create_vectorstore(documents):
    """Create vector store from documents"""
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    splits = text_splitter.split_documents(documents)
    
    # Create vector store
    embeddings = get_embeddings(st.session_state.api_key)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    return vectorstore

# Create RAG chain
def get_rag_chain(vectorstore):
    """Create RAG chain with history awareness"""
    llm = get_llm(st.session_state.api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # Contextualize question prompt
    contextualize_q_system_prompt = """Given a chat history and the latest user question \
    which might reference context in the chat history, formulate a standalone question \
    which can be understood without the chat history. Do NOT answer the question, \
    just reformulate it if needed and otherwise return it as is."""
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # Answer question prompt
    qa_system_prompt = """You are an assistant for question-answering tasks. \
    Use the following pieces of retrieved context to answer the question. \
    If you don't know the answer, just say that you don't know. \
    Use three sentences maximum and keep the answer concise.\n\n{context}"""
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    rag_chain = create_retrieval_chain(
        history_aware_retriever, 
        question_answer_chain
    )
    
    return rag_chain

# UI
st.title("🤖 Document Assistant")
st.markdown("Upload documents and ask questions using Retrieval-Augmented Generation")

# Sidebar
with st.sidebar:
    st.header("🔑 API Configuration")
    
    api_key_input = st.text_input(
        "Google API Key",
        type="password",
        placeholder="Enter your Google API key",
        help="Get your API key from https://aistudio.google.com/app/api-keys"
    )
    
    if api_key_input:
        st.session_state.api_key = api_key_input
        masked_key = api_key_input[:4] + "*" * (len(api_key_input) - 8) + api_key_input[-4:]
        st.success(f"✅ API Key Set: {masked_key}")
    
    st.divider()
    st.header("📄 Document Upload")
    
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("Process Documents", type="primary"):
        if uploaded_files:
            with st.spinner("Processing documents..."):
                # Load documents
                documents = load_documents(uploaded_files)
                
                if documents:
                    # Create vector store
                    st.session_state.vectorstore = create_vectorstore(documents)
                    st.success(f"✅ Processed {len(documents)} document chunks!")
                else:
                    st.error("No documents could be loaded")
        else:
            st.warning("Please upload files first")
    
    st.divider()
    
    # Clear chat button
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    
    st.divider()
    st.markdown("### 📊 Stats")
    st.metric("Messages", len(st.session_state.messages))
    st.metric("Documents Loaded", "Yes" if st.session_state.vectorstore else "No")
    
    # Add version label
    st.markdown("###### 🛠️ Whisnu - Version 1.0.0")

# Main chat interface
if not st.session_state.api_key:
    st.warning("🔑 Please enter your Google API key in the sidebar to get started")
elif st.session_state.vectorstore is None:
    st.info("👆 Please upload and process documents to start chatting")
else:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # Stop button
        stop_placeholder = st.empty()
        if stop_placeholder.button("Stop Generation", key="stop_gen"):
            st.stop()
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Get RAG chain
                rag_chain = get_rag_chain(st.session_state.vectorstore)
                
                # Get response
                response = rag_chain.invoke({
                    "input": prompt,
                    "chat_history": st.session_state.chat_history
                })
                
                answer = response["answer"]
                st.markdown(answer)
                
                # Update chat history
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.chat_history.extend([
                    HumanMessage(content=prompt),
                    AIMessage(content=answer)
                ])
                
                # Show source documents (optional)
                with st.expander("📚 Source Documents"):
                    for i, doc in enumerate(response["context"]):
                        st.markdown(f"**Source {i+1}:**")
                        st.text(doc.page_content[:300] + "...")
                        st.divider()
        
        stop_placeholder.empty()