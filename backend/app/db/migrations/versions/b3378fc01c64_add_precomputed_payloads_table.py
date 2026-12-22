"""add_precomputed_payloads_table

Revision ID: b3378fc01c64
Revises: a22625b06831
Create Date: 2026-12-21 12:00:00.000000
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'b3378fc01c64'
down_revision: Union[str, None] = 'a22625b06831'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'precomputed_payloads',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('cache_key', sa.String(length=128), nullable=False, unique=True, index=True),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table('precomputed_payloads')
