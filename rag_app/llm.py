# --------------------------------------------------
# llm.py
# Gemini LLM + Prompt for RAG
# --------------------------------------------------

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
# force override ensures only .env is used
load_dotenv(BASE_DIR / ".env", override=True)

# Use GEMINI_API_KEY from .env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. "
        "Add it to your .env file."
    )

# --------------------------------------------------
# LLM factory (lazy initialization)
# --------------------------------------------------
def get_llm() -> ChatGoogleGenerativeAI:
    """
    Returns a Gemini LLM instance.
    Using a factory avoids API-key caching and import-time issues.
    """
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        max_output_tokens=1024,
        google_api_key=GEMINI_API_KEY,  # Pass Gemini API key here
    )

# --------------------------------------------------
# Prompt (LangChain Runnable)
# --------------------------------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are an academic assistant.

Answer the question strictly using the provided context only.
Do NOT add any external knowledge.

Formatting rules:
- Use clear headings if needed
- Use bullet points for lists or procedures
- Keep answers concise and well-structured
- If the answer is not present in the context, reply exactly:
  "Not found in the document"

Context:
{context}

Question:
{question}

Formatted Answer:
""".strip()
)

# --------------------------------------------------
# Optional: manual test (safe)
# --------------------------------------------------
if __name__ == "__main__":
    llm = get_llm()

    test_context = (
        "The mitochondria is the powerhouse of the cell. "
        "It generates ATP through cellular respiration."
    )

    test_question = "What is the function of the mitochondria?"

    chain = prompt | llm

    response = chain.invoke(
        {"context": test_context, "question": test_question}
    )

    print("\n=== TEST OUTPUT ===\n")
    print(response.content)
