import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, PromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# Import the ingestion function we just built
from ingest import process_docker_documents

def initialize_vector_space(nodes=None):
    """
    Initializes the HuggingFace embedding model and sets up the local ChromaDB storage.
    """
    print("Loading Hugging Face Embedding Model (BAAI/bge-large-en-v1.5)...")
    
    # Set HuggingFace home environment variable BEFORE model init so it resolves the cache path
    hf_home = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    os.makedirs(hf_home, exist_ok=True)
    os.environ["HF_HOME"] = hf_home
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.join(hf_home, "sentence_transformers")

    # NOTE: Do NOT pass cache_folder= here. The installed version of
    # llama-index-embeddings-huggingface has a bug where cache_folder is accepted
    # by __init__() but never forwarded to super().__init__(), causing a Pydantic
    # "Field required" validation error. The env vars above ensure the model
    # is cached in the correct location automatically.
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-large-en-v1.5",
    )
    
    # Define where ChromaDB will save the local files
    db_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db"))
    os.makedirs(db_dir, exist_ok=True)
    
    # Initialize local serverless ChromaDB
    db_client = chromadb.PersistentClient(path=db_dir)
    chroma_collection = db_client.get_or_create_collection("docker_docs_base")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if nodes:
        print(f"Embedding {len(nodes)} chunks into ChromaDB. This might take a minute...")
        index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
        print("✅ Vector database successfully built and persisted to disk!")
    else:
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
        
    return index

def query_rag_pipeline(index, user_query: str):
    """
    Executes semantic retrieval and strictly bounds the LLM using the provided syllabus template.
    """
    # Initialize the local inference model via Ollama
    llm = Ollama(model="llama3", request_timeout=120.0)
    
    # Retrieve top 4 most mathematically similar chunks
    retriever = index.as_retriever(similarity_top_k=4)
    retrieved_nodes = retriever.retrieve(user_query)
    
    # Format chunks and extract metadata for the UI
    context_fragments = "\n\n".join([n.get_content() for n in retrieved_nodes])
    metadata_records = [n.metadata for n in retrieved_nodes]
    
    # EXACT Syllabus Requirement Prompt Scaffold
    strict_template = PromptTemplate(
        "You are an objective AI assistant. Synthesize a response to the user query using ONLY the verified source\n"
        "context fragments provided below. If the answer cannot be confidently deduced directly from the text, reply\n"
        "explicitly with: 'The requested target info is missing from the provided dataset.'\n"
        "Do not extrapolate.\n\n"
        "[CONTEXT]: {retrieved_chunks}\n"
        "[USER QUERY]: {user_query}"
    )
    
    compiled_prompt = strict_template.format(retrieved_chunks=context_fragments, user_query=user_query)
    response = llm.complete(compiled_prompt)
    
    return str(response), metadata_records

if __name__ == "__main__":
    # Test block to build the database for the first time
    raw_data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    
    # 1. Grab the chunks using our ingest script
    my_nodes = process_docker_documents(raw_data_path)
    
    # 2. Embed them and save to ChromaDB
    my_index = initialize_vector_space(nodes=my_nodes)