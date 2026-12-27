"""Add source locator, nullable source page number, OCR flag, and warnings to document_pages.

Revision ID: 0002_phase2_source_locators
Revises: 0001_initial_schema
Create Date: 2026-12-26 21:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_phase2_source_locators"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add additive Phase 2 source-location and OCR-awareness fields to document_pages."""
    op.add_column(
        "document_pages",
        sa.Column("source_page_number", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_pages",
        sa.Column("source_locator", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "document_pages",
        sa.Column(
            "needs_ocr",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "document_pages",
        sa.Column(
            "extraction_warnings",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.create_check_constraint(
        "positive_source_page_number",
        "document_pages",
        "source_page_number IS NULL OR source_page_number >= 1",
    )


def downgrade() -> None:
    """Remove additive Phase 2 columns from document_pages."""
    op.drop_constraint(
        "positive_source_page_number",
        "document_pages",
        type_="check",
    )
    op.drop_column("document_pages", "extraction_warnings")
    op.drop_column("document_pages", "needs_ocr")
    op.drop_column("document_pages", "source_locator")
    op.drop_column("document_pages", "source_page_number")
