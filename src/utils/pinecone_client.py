import os
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

# Initialize Pinecone client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME = os.getenv("PINECONE_INDEX", "rag-pipeline")
DIMENSION = 384  # sentence-transformers/all-MiniLM-L6-v2 output size


def get_or_create_index():
    """Get existing index or create new one."""
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Index {INDEX_NAME} created successfully")
    else:
        print(f"Index {INDEX_NAME} already exists")

    return pc.Index(INDEX_NAME)


def get_index():
    return pc.Index(INDEX_NAME)