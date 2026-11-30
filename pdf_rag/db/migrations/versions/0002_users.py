"""users and per-user document ownership

Existing documents have no owner, so their index rows are removed. The PDF files
stay on disk; re-import them for a user with scripts/import_pdfs.py.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-30
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )

    op.execute("DELETE FROM documents")
    op.add_column("documents", sa.Column("user_id", sa.UUID(), nullable=False))
    op.create_foreign_key(
        "fk_documents_user_id", "documents", "users", ["user_id"], ["id"], ondelete="CASCADE"
    )
    op.create_index("ix_documents_user_id", "documents", ["user_id"])
    op.drop_constraint("uq_documents_filename", "documents", type_="unique")
    op.create_unique_constraint("uq_documents_user_filename", "documents", ["user_id", "filename"])


def downgrade() -> None:
    op.drop_constraint("uq_documents_user_filename", "documents", type_="unique")
    op.execute("DELETE FROM documents")
    op.create_unique_constraint("uq_documents_filename", "documents", ["filename"])
    op.drop_index("ix_documents_user_id", table_name="documents")
    op.drop_constraint("fk_documents_user_id", "documents", type_="foreignkey")
    op.drop_column("documents", "user_id")
    op.drop_table("users")
