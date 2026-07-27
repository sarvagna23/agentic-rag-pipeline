from langgraph.graph import StateGraph, END
from src.agents.state import AgentState
from src.agents.nodes import retrieval_agent, rag_agent, judge_agent, should_retry


def build_pipeline():
    """
    Build the agentic RAG pipeline as a LangGraph graph.

    Flow:
    retrieval → rag → judge → (approve → END) or (retry → rag → judge → ...)
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("retrieval", retrieval_agent)
    graph.add_node("rag", rag_agent)
    graph.add_node("judge", judge_agent)

    # Entry point
    graph.set_entry_point("retrieval")

    # Edges
    graph.add_edge("retrieval", "rag")
    graph.add_edge("rag", "judge")

    # Conditional edge — retry or end
    graph.add_conditional_edges(
        "judge",
        should_retry,
        {
            "retry": "rag",   # go back to RAG agent with feedback
            "end": END,
        }
    )

    return graph.compile()


# Singleton pipeline instance
pipeline = build_pipeline()


def run_query(query: str) -> dict:
    initial_state = AgentState(query=query)
    final_state = pipeline.invoke(initial_state)

    # LangGraph returns a dict when using Pydantic models
    if isinstance(final_state, dict):
        retrieved_docs = final_state.get("retrieved_docs", [])
        return {
            "query": final_state.get("query", query),
            "answer": final_state.get("final_answer") or final_state.get("answer", ""),
            "judge_score": final_state.get("judge_score", 0),
            "judge_feedback": final_state.get("judge_feedback", ""),
            "retry_count": final_state.get("retry_count", 0),
            "status": final_state.get("status", "unknown"),
            "sources": [
                {"id": doc.get("id"), "source": doc.get("source"), "score": doc.get("score")}
                if isinstance(doc, dict) else
                {"id": doc.id, "source": doc.source, "score": doc.score}
                for doc in retrieved_docs
            ],
        }

    return {
        "query": final_state.query,
        "answer": final_state.final_answer or final_state.answer,
        "judge_score": final_state.judge_score,
        "judge_feedback": final_state.judge_feedback,
        "retry_count": final_state.retry_count,
        "status": final_state.status,
        "sources": [
            {"id": doc.id, "source": doc.source, "score": doc.score}
            for doc in final_state.retrieved_docs
        ],
    }