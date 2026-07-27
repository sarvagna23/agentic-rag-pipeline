import os
import uuid
import json
from dotenv import load_dotenv
from src.utils.embeddings import embed_batch, chunk_text
from src.utils.pinecone_client import get_or_create_index

load_dotenv()


def ingest_document(text: str, source: str = "manual") -> dict:
    """
    Ingest a document into Pinecone:
    1. Chunk the text into overlapping pieces
    2. Embed all chunks in one batch
    3. Upsert to Pinecone with metadata
    """
    print(f"Ingesting document from source: {source}")

    # Step 1 — chunk
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    print(f"  Created {len(chunks)} chunks")

    # Step 2 — embed all chunks in one batch call
    embeddings = embed_batch(chunks)
    print(f"  Generated {len(embeddings)} embeddings")

    # Step 3 — prepare vectors for Pinecone
    vectors = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vectors.append({
            "id": f"{source}-{uuid.uuid4().hex[:8]}-{i}",
            "values": embedding,
            "metadata": {
                "text": chunk,
                "source": source,
                "chunk_index": i,
            }
        })

    # Step 4 — upsert to Pinecone in batches of 100
    index = get_or_create_index()
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch)

    print(f"  Upserted {len(vectors)} vectors to Pinecone")
    return {
        "source": source,
        "chunks": len(chunks),
        "vectors_stored": len(vectors),
    }


def ingest_sample_documents():
    """Ingest sample documents to test the pipeline."""
    documents = [
        {
            "source": "aws-overview",
            "text": """
Amazon Web Services (AWS) is the world's most comprehensive and broadly adopted cloud platform.
AWS offers over 200 fully featured services from data centers globally.
Millions of customers including the fastest-growing startups, largest enterprises, and leading
government agencies are using AWS to lower costs, become more agile, and innovate faster.

AWS key services include:
- EC2 (Elastic Compute Cloud): Virtual servers in the cloud
- S3 (Simple Storage Service): Object storage with industry-leading scalability
- RDS (Relational Database Service): Managed relational databases
- Lambda: Serverless compute that runs code without provisioning servers
- CloudWatch: Monitoring and observability service
- EKS (Elastic Kubernetes Service): Managed Kubernetes service

AWS operates in 31 geographic regions around the world, each consisting of multiple
Availability Zones. Each Availability Zone consists of one or more discrete data centers
with redundant power, networking, and connectivity.
            """
        },
        {
            "source": "langchain-overview",
            "text": """
LangChain is a framework for developing applications powered by language models.
It enables applications that are context-aware and can reason about how to answer.

Key components of LangChain:
- Chains: Sequences of calls to LLMs or other utilities
- Agents: LLMs that decide which actions to take using tools
- Memory: Persistence of state between calls
- Retrieval: Fetching relevant data from external sources

LangGraph is an extension of LangChain for building stateful multi-actor applications.
It models the pipeline as a directed graph where nodes are agents and edges define
the flow between them. LangGraph supports cycles, which enables retry loops and
human-in-the-loop patterns.

Vector databases like Pinecone store embeddings for semantic search.
RAG (Retrieval Augmented Generation) combines retrieval with generation to ground
LLM responses in real documents rather than hallucinated knowledge.
            """
        },
        {
            "source": "mlops-overview",
            "text": """
MLOps (Machine Learning Operations) is a set of practices that combines ML, DevOps,
and data engineering to deploy and maintain ML systems in production.

Key MLOps practices:
- Experiment tracking: Logging parameters, metrics, and artifacts (MLflow, Weights & Biases)
- Model versioning: Tracking which model version is in production
- CI/CD for ML: Automated testing and deployment of ML models
- Model monitoring: Detecting data drift and model degradation
- Feature stores: Centralized repository for ML features

MLflow is an open-source platform for managing ML lifecycle including:
- Tracking experiments with parameters and metrics
- Packaging ML code into reproducible runs
- Sharing and deploying models via Model Registry
- Serving models as REST APIs

Data drift occurs when the statistical properties of the model input change over time,
causing model performance to degrade. Monitoring for drift is critical in production ML systems.
            """
        },
    ]

    results = []
    for doc in documents:
        result = ingest_document(doc["text"], doc["source"])
        results.append(result)

    print(f"\nIngestion complete — {len(results)} documents ingested")
    return results


if __name__ == "__main__":
    ingest_sample_documents()