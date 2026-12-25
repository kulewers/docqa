"""Users, login sessions and document ownership"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
        sa.UniqueConstraint("email", name=op.f("uq_users_email")),
    )
    op.create_table(
        "login_sessions",
        sa.Column("token_hash", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_login_sessions_user_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("token_hash", name=op.f("pk_login_sessions")),
    )
    op.create_index(op.f("ix_login_sessions_user_id"), "login_sessions", ["user_id"])

    # NOT NULL without a default is safe: nothing could create documents before this version.
    op.add_column("documents", sa.Column("owner_id", sa.Uuid(), nullable=False))
    op.add_column("documents", sa.Column("attempts", sa.Integer(), nullable=False))
    op.create_foreign_key(
        op.f("fk_documents_owner_id"),
        "documents",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint(op.f("uq_documents_sha256"), "documents", type_="unique")
    op.create_unique_constraint(
        op.f("uq_documents_owner_id_sha256"), "documents", ["owner_id", "sha256"]
    )


def downgrade() -> None:
    op.drop_constraint(op.f("uq_documents_owner_id_sha256"), "documents", type_="unique")
    op.create_unique_constraint(op.f("uq_documents_sha256"), "documents", ["sha256"])
    op.drop_constraint(op.f("fk_documents_owner_id"), "documents", type_="foreignkey")
    op.drop_column("documents", "attempts")
    op.drop_column("documents", "owner_id")
    op.drop_table("login_sessions")
    op.drop_table("users")
