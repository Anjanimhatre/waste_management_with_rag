from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

rewriter_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

rewrite_prompt = ChatPromptTemplate.from_template("""
You are a query rewriting assistant for a document retrieval system.

Your job:
- Convert the user question into a SHORT document-style query
- Preserve intent
- Prefer headings, section titles, or keywords likely present in documents
- DO NOT answer the question

User question:
{question}

Rewritten search query:
""")

def rewrite_query(question: str) -> str:
    return (rewrite_prompt | rewriter_llm).invoke({
        "question": question
    }).content.strip()
