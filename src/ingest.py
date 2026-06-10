import os
import re
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import TokenTextSplitter


def clean_text_content(text: str) -> str:
    """
    Cleans raw text data by dropping invalid characters and bad HTML markers.
    Fulfills the Data Stewardship requirement.
    """
    # Remove hidden HTML script and style tags that might confuse the LLM
    text = re.sub(r'<script.*?>.*?</script>', '', text, flags=re.DOTALL)
    text = re.sub(r'<style.*?>.*?</style>', '', text, flags=re.DOTALL)
    
    # Strip lingering HTML comments
    text = re.sub(r'', '', text, flags=re.DOTALL)
    
    # Keep only standard printable characters (removes weird encoding artifacts)
    text = re.sub(r'[^\x20-\x7E\n]', '', text)
    
    return text

def process_docker_documents(input_dir: str):
    """
    Loads documents from the directory, cleans the text safely, and applies chunking.
    """
    print(f"Scanning '{input_dir}' for Docker documentation...")
    
    if not os.path.exists(input_dir) or not os.listdir(input_dir):
        raise FileNotFoundError(f"Error: No files found in {input_dir}.")

    # 1. Load data natively
    reader = SimpleDirectoryReader(
        input_dir=input_dir,
        recursive=True,
        required_exts=[".md", ".txt"]
    )
    documents = reader.load_data()

    print(f"Loaded {len(documents)} source files. Cleaning formatting...")

    # 2. Extract, clean, and create fresh Document objects
    cleaned_documents = []
    for doc in documents:
        raw_text = doc.get_content()
        pure_text = clean_text_content(raw_text)
        
        # Package the cleaned text back into a new Document, preserving the original file metadata
        cleaned_documents.append(Document(text=pure_text, metadata=doc.metadata))

    print("Initializing TokenTextSplitter...")

    # 3. Apply strict 500-token chunks with a 10% overlap (50 tokens)
    splitter = TokenTextSplitter(chunk_size=500, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(cleaned_documents)
    
    print(f"✅ Success! Split data into {len(nodes)} overlapping context chunks.")
    return nodes

if __name__ == "__main__":
    # This allows us to test the script independently before connecting the UI
    RAW_DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    
    try:
        processed_nodes = process_docker_documents(RAW_DATA_PATH)
        print("\nSample Chunk Metadata:", processed_nodes[0].metadata)
        print("Sample Chunk Text Preview:", processed_nodes[0].get_content()[:100], "...")
    except Exception as e:
        print(e)