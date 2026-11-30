"""Index every PDF in data/uploads that is not yet in the vector store.

Run this after switching embedding models or restoring uploads from a backup.
"""

from pdf_rag.services.documents import index_missing_documents


def main():
    results = index_missing_documents()
    if not results:
        print("Everything is already indexed.")
    for result in results:
        print(f"Indexed {result.filename}: {result.total_pages} pages, {result.total_chunks} chunks")


if __name__ == "__main__":
    main()
