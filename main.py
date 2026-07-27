import uvicorn
from src.utils.pinecone_client import get_or_create_index

if __name__ == "__main__":
    print("Initializing Pinecone index...")
    get_or_create_index()
    print("Starting Agentic RAG Pipeline API...")
    uvicorn.run("src.api.routes:app", host="0.0.0.0", port=8000, reload=True)