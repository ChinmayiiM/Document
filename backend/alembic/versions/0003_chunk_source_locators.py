"""Add source_page_number and source_locator to document_chunks for exact citation attribution.

Revision ID: 0003_chunk_source_locators
Revises: 0002_phase2_source_locators
Create Date: 2026-12-27 14:25:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_chunk_source_locators"
down_revision: str | Sequence[str] | None = "0002_phase2_source_locators"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable source_page_number and source_locator columns to document_chunks."""
    op.add_column(
        "document_chunks",
        sa.Column("source_page_number", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("source_locator", sa.String(length=255), nullable=True),
    )
    op.create_check_constraint(
        "positive_chunk_source_page_number",
        "document_chunks",
        "source_page_number IS NULL OR source_page_number >= 1",
    )


def downgrade() -> None:
    """Remove Phase 3 source-locator columns from document_chunks."""
    op.drop_constraint(
        "positive_chunk_source_page_number",
        "document_chunks",
        type_="check",
    )
    op.drop_column("document_chunks", "source_locator")
    op.drop_column("document_chunks", "source_page_number")
