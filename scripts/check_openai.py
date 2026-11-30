"""Verify that the OpenAI key in .env works for both chat and embeddings."""

from pdf_rag.core.config import get_settings
from pdf_rag.core.llm import get_embeddings, get_llm


def main():
    settings = get_settings()
    print(f"Chat model:      {settings.openai_chat_model}")
    print(f"Embedding model: {settings.openai_embedding_model}")

    reply = get_llm().invoke("Reply with exactly: OPENAI_CONNECTION_OK")
    print("Chat reply:", reply.content)

    vector = get_embeddings().embed_query("hello")
    print("Embedding dimensions:", len(vector))


if __name__ == "__main__":
    main()
