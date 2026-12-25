"""Keyword search with BM25, and no quotes from deleted documents"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Needs a server that loads the extension at startup, as the image in `database/` does.
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
    op.execute(
        "CREATE INDEX ix_chunks_bm25 ON chunks "
        "USING bm25 ((coalesce(heading, '') || ' ' || content)) WITH (text_config = 'english')"
    )
    # From now on, deleting a document removes its text from conversations. Catch up on those that
    # were deleted earlier.
    op.execute("""
        UPDATE turns AS t
        SET citations = (
            SELECT jsonb_agg(
                CASE WHEN d.id IS NULL
                     THEN c.value || '{"heading": null, "content": null, "quotes": []}'
                     ELSE c.value
                END
                ORDER BY c.position
            )
            FROM jsonb_array_elements(t.citations) WITH ORDINALITY AS c(value, position)
            LEFT JOIN documents AS d ON d.id = CAST(c.value ->> 'document_id' AS uuid)
        )
        WHERE t.answerable
    """)


def downgrade() -> None:
    # Removed quotes cannot be restored. The extension stays: other schemas in the
    # same database may use it.
    op.drop_index("ix_chunks_bm25", table_name="chunks")
