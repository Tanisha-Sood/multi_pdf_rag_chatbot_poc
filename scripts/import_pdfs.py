"""Import PDFs from disk into a user's account (creating the user if needed).

    python scripts/import_pdfs.py --email you@example.com path/to/*.pdf
"""

import argparse
import getpass
from pathlib import Path

from pdf_rag.services import auth, documents


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--email", required=True)
    parser.add_argument("pdfs", nargs="+", type=Path)
    args = parser.parse_args()

    user = auth.get_user_by_email(args.email)
    if user is None:
        password = getpass.getpass(f"No account for {args.email}. Choose a password: ")
        user = auth.register_user(args.email, password)
        print(f"Created account {user.email}")

    for path in args.pdfs:
        try:
            result = documents.ingest_pdf(user.id, path.name, path.read_bytes())
            print(f"Imported {result.filename}: {result.total_pages} pages, {result.total_chunks} chunks")
        except documents.DuplicateDocumentError:
            print(f"Skipped {path.name}: already imported")
        except Exception as error:
            print(f"Failed {path.name}: {error}")


if __name__ == "__main__":
    main()
