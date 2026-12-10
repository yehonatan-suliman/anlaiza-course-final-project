"""seed admin staff

Revision ID: f026bc9762c5
Revises: 2d6b983f34b2
Create Date: 2026-12-09 22:18:50.574692

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f026bc9762c5'
down_revision: Union[str, Sequence[str], None] = '2d6b983f34b2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


ADMIN_USER_ID = "286549393618763777"

staff_table = sa.table(
    "staff",
    sa.column("user_id", sa.String),
    sa.column("role", sa.String),
)


def upgrade() -> None:
    """Add the admin user to the staff table."""
    op.bulk_insert(staff_table, [{"user_id": ADMIN_USER_ID, "role": "admin"}])


def downgrade() -> None:
    """Remove the admin user."""
    op.execute(staff_table.delete().where(staff_table.c.user_id == ADMIN_USER_ID))
