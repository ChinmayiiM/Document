"""Make document_chunks.page_start and page_end nullable for non-paginated DOCX/TXT chunks.

Revision ID: 0004_nullable_chunk_page_range
Revises: 0003_chunk_source_locators
Create Date: 2026-12-27 20:45:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_nullable_chunk_page_range"
down_revision: str | Sequence[str] | None = "0003_chunk_source_locators"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_POSITIVE_PAGE_START = "ck_document_chunks_positive_page_start"
_VALID_PAGE_RANGE = "ck_document_chunks_valid_page_range"


def upgrade() -> None:
    """Allow NULL page_start/page_end for DOCX/TXT chunks while enforcing valid PDF ranges."""
    op.drop_constraint(op.f(_POSITIVE_PAGE_START), "document_chunks", type_="check")
    op.drop_constraint(op.f(_VALID_PAGE_RANGE), "document_chunks", type_="check")

    op.alter_column(
        "document_chunks",
        "page_start",
        existing_type=sa.Integer(),
        nullable=True,
    )
    op.alter_column(
        "document_chunks",
        "page_end",
        existing_type=sa.Integer(),
        nullable=True,
    )

    op.create_check_constraint(
        op.f(_POSITIVE_PAGE_START),
        "document_chunks",
        "page_start IS NULL OR page_start >= 1",
    )
    op.create_check_constraint(
        op.f(_VALID_PAGE_RANGE),
        "document_chunks",
        "(page_start IS NULL AND page_end IS NULL) OR "
        "(page_start IS NOT NULL AND page_end IS NOT NULL AND page_end >= page_start)",
    )


def downgrade() -> None:
    """Restore NOT NULL page_start/page_end only if no non-paginated NULL rows exist."""
    bind = op.get_bind()
    null_count = bind.execute(
        sa.text(
            "SELECT COUNT(*) FROM document_chunks "
            "WHERE page_start IS NULL OR page_end IS NULL"
        )
    ).scalar_one()
    if null_count > 0:
        raise RuntimeError(
            "Cannot safely downgrade 0004_nullable_chunk_page_range: "
            f"{null_count} row(s) in document_chunks have NULL page_start or page_end "
            "(non-paginated DOCX/TXT chunks). Remove or migrate those rows before downgrading."
        )

    op.drop_constraint(op.f(_POSITIVE_PAGE_START), "document_chunks", type_="check")
    op.drop_constraint(op.f(_VALID_PAGE_RANGE), "document_chunks", type_="check")

    op.alter_column(
        "document_chunks",
        "page_start",
        existing_type=sa.Integer(),
        nullable=False,
    )
    op.alter_column(
        "document_chunks",
        "page_end",
        existing_type=sa.Integer(),
        nullable=False,
    )

    op.create_check_constraint(
        op.f(_POSITIVE_PAGE_START),
        "document_chunks",
        "page_start >= 1",
    )
    op.create_check_constraint(
        op.f(_VALID_PAGE_RANGE),
        "document_chunks",
        "page_end >= page_start",
    )
