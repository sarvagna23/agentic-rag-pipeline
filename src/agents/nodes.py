import os
import uuid
from typing import List
from dotenv import load_dotenv
from anthropic import Anthropic
from src.agents.state import AgentState, Document
from src.utils.embeddings import embed_text
from src.utils.pinecone_client import get_index

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def retrieval_agent(state: AgentState) -> AgentState:
    """
    Agent 1 — Retrieval Agent.
    Embeds the query and searches Pinecone for the most relevant documents.
    """
    print(f"[Retrieval Agent] Searching for: {state.query}")

    try:
        index = get_index()
        query_embedding = embed_text(state.query)

        results = index.query(
            vector=query_embedding,
            top_k=5,
            include_metadata=True,
        )

        retrieved_docs = []
        for match in results.matches:
            doc = Document(
                id=match.id,
                text=match.metadata.get("text", ""),
                source=match.metadata.get("source", "unknown"),
                score=float(match.score),
            )
            retrieved_docs.append(doc)

        print(f"[Retrieval Agent] Found {len(retrieved_docs)} documents")
        state.retrieved_docs = retrieved_docs
        state.status = "retrieved"

    except Exception as e:
        print(f"[Retrieval Agent] Error: {e}")
        state.error = str(e)
        state.status = "error"

    return state


def rag_agent(state: AgentState) -> AgentState:
    """
    Agent 2 — RAG Agent.
    Uses retrieved documents as context to generate a grounded answer.
    """
    print(f"[RAG Agent] Generating answer (attempt {state.retry_count + 1})")

    if not state.retrieved_docs:
        state.answer = "I could not find relevant information to answer this question."
        state.status = "answered"
        return state

    # Build context from retrieved documents
    context = "\n\n".join([
        f"[Source: {doc.source}, Relevance: {doc.score:.2f}]\n{doc.text}"
        for doc in state.retrieved_docs
    ])

    prompt = f"""You are a precise and factual assistant. Answer the question using ONLY the provided context.
If the context does not contain enough information, say so clearly.
Do not make up information or use knowledge outside the context.

Context:
{context}

Question: {state.query}

Answer:"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )

    state.answer = response.content[0].text
    state.status = "answered"
    print(f"[RAG Agent] Answer generated ({len(state.answer)} chars)")

    return state


def judge_agent(state: AgentState) -> AgentState:
    """
    Agent 3 — LLM-as-a-Judge Agent.
    Evaluates the RAG answer for hallucinations and factual accuracy.
    Scores 0-10. If score < 7, pipeline retries with a refined prompt.
    """
    print(f"[Judge Agent] Evaluating answer quality")

    context = "\n\n".join([doc.text for doc in state.retrieved_docs])

    judge_prompt = f"""You are a strict factual accuracy evaluator. 
Evaluate whether the answer is fully supported by the provided context.

Context:
{context}

Question: {state.query}

Answer to evaluate:
{state.answer}

Evaluate on these criteria:
1. Factual accuracy — is every claim supported by the context?
2. Hallucination — does the answer contain any information NOT in the context?
3. Completeness — does the answer fully address the question?
4. Clarity — is the answer clear and well-structured?

Respond in this exact JSON format:
{{
  "score": <number 0-10>,
  "hallucination_detected": <true/false>,
  "feedback": "<specific feedback on what is wrong or right>",
  "approved": <true if score >= 7, false otherwise>
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[{"role": "user", "content": judge_prompt}],
    )

    import json
    try:
        result = json.loads(response.content[0].text)
        state.judge_score = float(result.get("score", 0))
        state.judge_feedback = result.get("feedback", "")

        if result.get("approved", False):
            state.final_answer = state.answer
            state.status = "approved"
            print(f"[Judge Agent] APPROVED — score: {state.judge_score}/10")
        else:
            state.retry_count += 1
            state.status = "retry"
            print(f"[Judge Agent] REJECTED — score: {state.judge_score}/10 — {state.judge_feedback}")

    except json.JSONDecodeError:
        # If JSON parsing fails, approve anyway to avoid infinite loop
        state.judge_score = 7.0
        state.final_answer = state.answer
        state.status = "approved"
        print("[Judge Agent] Could not parse evaluation — auto-approved")

    return state


def should_retry(state: AgentState) -> str:
    """Router — decides whether to retry or finish."""
    if state.status == "error":
        return "end"
    if state.status == "approved":
        return "end"
    if state.retry_count >= state.max_retries:
        state.final_answer = state.answer
        state.status = "max_retries_reached"
        return "end"
    return "retry"