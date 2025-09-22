"""
RAG demo for a pizza restaurant domain using:
- Ollama for both embedding & generation
- Chroma as the local vector DB
- LangChain to wire up everything
"""

import os
import sys
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_ollama.llms import OllamaLLM
from vector import retriever, format_documents_for_prompt

#### CONFIGURATION ####
load_dotenv()

MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2")
MODEL_KWARGS = {
    "temperature": float(os.environ.get("GEN_TEMPERATURE", 0.2)),
}

#### MODEL ####
model = OllamaLLM(model=MODEL_NAME, **MODEL_KWARGS)

#### PROMPTS ####
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful, truthful assistant for a pizza restaurant."
                "Only use the provided review snippets as evidence; if the reviews "
                "dont contain the answer, say you arent sure. Cite short snippets when relevant"
            )
        ),
        MessagesPlaceholder("context_messages"),
        (
            "user",
            (
                "Question: {question}\n\n"
                "Relevant reviews: \n{reviews}\n\n"
                "Instructions:\n"
                "- Answer concisely (3–6 sentences).\n"
                "- If you infer, say so. If unknown, say you don't know.\n"
                "- Where helpful, include short citations."
            )
        )
    ]
)

#### CHAIN ####
rag_chain = (
    RunnableParallel(question=RunnablePassthrough(), docs=retriever)
    .assign(
        reviews=lambda x: format_documents_for_prompt(x["docs"]),
        context_messages=lambda _: [],
    )
    .pick(["question", "reviews", "context_messages"])
    | prompt
    | model
    | StrOutputParser()
)

def main() -> None:
    print("🍕 Restaurant RAG Demo. Type 'q' to exit.\n")
    try:
        while True:
            question = input("What would you like to ask? > ").strip()
            if question.lower() == "q":
                print("Goodbye !")
                break

            print("\nThinking...\n")
            answer = rag_chain.invoke(question)
            print("=== Answer ===\n")
            print(answer)

            docs = retriever.invoke(question)
            print("\n=== Sources ===")
            for doc in docs:
                meta = doc.metadata or {}
                title = meta.get("title", "No title")
                rating = meta.get("rating", "N/A")
                date = meta.get("date", "N/A")
                print(f"- {title} | Rating: {rating} | Date: {date}")
            print("\n")

    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye !")
        sys.exit(0)

if __name__ == "__main__":
    main()