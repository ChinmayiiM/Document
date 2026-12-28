"""Add nullable source_id, source_locator, and section_title to message_citations.

Revision ID: 0005_citation_source_locators
Revises: 0004_nullable_chunk_page_range
Create Date: 2026-12-28 22:05:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_citation_source_locators"
down_revision: str | Sequence[str] | None = "0004_nullable_chunk_page_range"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Persist full citation locator metadata for PDF, DOCX, and TXT sources."""
    op.add_column(
        "message_citations",
        sa.Column("source_id", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "message_citations",
        sa.Column("source_locator", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "message_citations",
        sa.Column("section_title", sa.String(length=512), nullable=True),
    )


def downgrade() -> None:
    """Remove additive citation locator metadata columns."""
    op.drop_column("message_citations", "section_title")
    op.drop_column("message_citations", "source_locator")
    op.drop_column("message_citations", "source_id")
