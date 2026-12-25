"""Embeddings"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Both are empty for documents processed before this version. `python -m docqa.reindex` fills
    # them in; until then, search skips those documents.
    op.add_column("documents", sa.Column("embedding_model", sa.Text(), nullable=True))
    op.add_column("chunks", sa.Column("embedding", Vector(384), nullable=True))


def downgrade() -> None:
    op.drop_column("chunks", "embedding")
    op.drop_column("documents", "embedding_model")
