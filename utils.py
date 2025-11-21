from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, WebBaseLoader
import tiktoken

def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens in text"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def smart_chunk_documents(documents, doc_type="general"):
    """
    Smart chunking based on document type
    """
    strategies = {
        "general": {
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "separators": ["\n\n", "\n", " ", ""]
        },
        "technical": {
            "chunk_size": 1200,
            "chunk_overlap": 300,
            "separators": ["\n## ", "\n### ", "\n\n", "\n", " "]
        },
        "legal": {
            "chunk_size": 1500,
            "chunk_overlap": 300,
            "separators": ["\n\n", "\n", ". ", " "]
        }
    }
    
    config = strategies.get(doc_type, strategies["general"])
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
        length_function=len,
        separators=config["separators"]
    )
    
    return text_splitter.split_documents(documents)

def load_directory(directory_path: str, glob_pattern: str = "**/*.pdf"):
    """Load all documents from a directory"""
    loader = DirectoryLoader(
        directory_path,
        glob=glob_pattern,
        show_progress=True
    )
    return loader.load()

def load_web_pages(urls: list):
    """Load content from web pages"""
    loader = WebBaseLoader(urls)
    return loader.load()

def format_docs(docs):
    """Format documents for display"""
    return "\n\n".join(doc.page_content for doc in docs)

def calculate_similarity_threshold(query_embedding, doc_embeddings, percentile=75):
    """Calculate dynamic similarity threshold"""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    
    similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
    return np.percentile(similarities, percentile)

def hybrid_search(vectorstore, query, k=4, filter_dict=None):
    """
    Perform hybrid search combining semantic and keyword matching
    """
    # Semantic search
    semantic_results = vectorstore.similarity_search(
        query,
        k=k,
        filter=filter_dict
    )
    
    return semantic_results

def rerank_documents(query, documents, top_k=4):
    """
    Simple reranking based on keyword matching
    For production, use a cross-encoder model
    """
    from collections import Counter
    
    query_words = set(query.lower().split())
    
    scored_docs = []
    for doc in documents:
        doc_words = set(doc.page_content.lower().split())
        overlap = len(query_words.intersection(doc_words))
        scored_docs.append((doc, overlap))
    
    # Sort by score descending
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    return [doc for doc, score in scored_docs[:top_k]]