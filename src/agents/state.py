from pydantic import BaseModel, Field
from typing import List, Optional, Annotated
import operator


class Document(BaseModel):
    id: str
    text: str
    source: str
    score: float = 0.0


class AgentState(BaseModel):
    # User query
    query: str = ""

    # Retrieved documents from Pinecone
    retrieved_docs: List[Document] = Field(default_factory=list)

    # Generated answer from RAG agent
    answer: str = ""

    # Judge evaluation score (0-10)
    judge_score: float = 0.0

    # Judge feedback
    judge_feedback: str = ""

    # Number of retry attempts
    retry_count: int = 0

    # Maximum retries allowed
    max_retries: int = 3

    # Final approved answer
    final_answer: str = ""

    # Pipeline status
    status: str = "pending"

    # Error message if any
    error: str = ""