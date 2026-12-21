"""add_unique_constraints_prediction_and_anomaly

Revision ID: a22625b06831
Revises: 27ada66e20e2
Create Date: 2026-12-18 11:31:14.183771
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'a22625b06831'
down_revision: Union[str, None] = '27ada66e20e2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    conn = op.get_bind()

    del_pred = conn.execute(
        sa.text(
            """
            DELETE FROM prediction_records
            WHERE id NOT IN (
                SELECT MIN(id)
                FROM prediction_records
                GROUP BY symbol, model_version, horizon_days, target_timestamp
            )
            """
        )
    )
    print(f"[a22625b06831] Removed {del_pred.rowcount or 0} duplicate prediction_records rows")

    del_anom = conn.execute(
        sa.text(
            """
            DELETE FROM anomaly_alerts
            WHERE id NOT IN (
                SELECT MIN(id)
                FROM anomaly_alerts
                GROUP BY subject_type, subject_id, model_name
            )
            """
        )
    )
    print(f"[a22625b06831] Removed {del_anom.rowcount or 0} duplicate anomaly_alerts rows")

    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.create_unique_constraint(
            "uq_prediction_sym_model_horizon_ts",
            ["symbol", "model_version", "horizon_days", "target_timestamp"],
        )

    with op.batch_alter_table("anomaly_alerts") as batch_op:
        batch_op.create_unique_constraint(
            "uq_anomaly_subject_model",
            ["subject_type", "subject_id", "model_name"],
        )


def downgrade() -> None:
    with op.batch_alter_table("anomaly_alerts") as batch_op:
        batch_op.drop_constraint("uq_anomaly_subject_model", type_="unique")

    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.drop_constraint("uq_prediction_sym_model_horizon_ts", type_="unique")
