# --------------------------------------------------
# rag_chain.py
# Retrieval-Augmented Generation (RAG) logic
# --------------------------------------------------

from typing import List
import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from .llm import get_llm, prompt

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Safety limits
# --------------------------------------------------
MAX_CONTEXT_CHARS = 12_000
MIN_CONTEXT_CHARS = 300

# --------------------------------------------------
# Main RAG function
# --------------------------------------------------
def rag_answer(question: str, contexts: List[str]) -> str:
    """
    Generate a structured answer using Retrieval-Augmented Generation (RAG)
    strictly based on the provided contexts.
    Answer clearly and well-structured.
    Use headings and bullet points.
    Avoid unnecessary repetition.
    Explain as per user instructions.

    """

    # -------------------------------
    # Validation
    # -------------------------------
    if not question or not question.strip():
        return "Please provide a valid question."

    if not contexts:
        return "No relevant information found in the document."

    # -------------------------------
    # Context preparation
    # -------------------------------
    context_text = "\n\n---\n\n".join(contexts)
    context_text = context_text[:MAX_CONTEXT_CHARS]

    if len(context_text) < MIN_CONTEXT_CHARS:
        logger.warning(
            "Context is very small (%d chars); answer quality may be reduced.",
            len(context_text),
        )

    # -------------------------------
    # Question reinforcement
    # -------------------------------
    enhanced_question = (
        f"{question}\n\n"
        "Answer clearly, accurately, and step by step where appropriate."
    )

    # -------------------------------
    # Build RAG chain
    # -------------------------------
    llm = get_llm()

    chain = (
        {
            "context": RunnablePassthrough(),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # -------------------------------
    # Invoke
    # -------------------------------
    try:
        response = chain.invoke(
            {
                "context": context_text,
                "question": enhanced_question,
            }
        )

        response = response.strip()

        if not response:
            return "The model could not generate a meaningful answer."

        return response

    except Exception:
        logger.exception("RAG answer generation failed")
        return "An internal error occurred while generating the answer."
