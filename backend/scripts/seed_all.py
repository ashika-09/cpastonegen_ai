import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import app.models  # noqa: F401,E402
from app.db.base import Base  # noqa: E402
from app.db.session import SessionLocal, engine, ensure_database_extensions  # noqa: E402
from app.models.subscription_plan import SubscriptionPlan  # noqa: E402
from scripts import seed_audit, seed_auth, seed_procurement, seed_products  # noqa: E402


def bootstrap_schema() -> None:
    ensure_database_extensions()
    Base.metadata.create_all(bind=engine)


def seed_subscription_plans() -> None:
    db = SessionLocal()
    try:
        free_plan = db.query(SubscriptionPlan).filter(SubscriptionPlan.plan_code == "free").one_or_none()
        if free_plan and not free_plan.feature_exports:
            free_plan.feature_exports = True
            db.commit()

        if db.query(SubscriptionPlan).count() > 0:
            return

        db.add_all(
            [
                SubscriptionPlan(
                    plan_code="free",
                    name="Free Trial",
                    price=0.0,
                    max_users=5,
                    max_warehouses=2,
                    max_products=100,
                    feature_barcode=False,
                    feature_warehouses=True,
                    feature_procurement=False,
                    feature_analytics=False,
                    feature_exports=True,
                    feature_audit_logs=True,
                    description="For small teams starting their inventory system.",
                    storage_limit_gb=10,
                ),
                SubscriptionPlan(
                    plan_code="pro",
                    name="Professional",
                    price=99.0,
                    max_users=25,
                    max_warehouses=10,
                    max_products=5000,
                    feature_barcode=True,
                    feature_warehouses=True,
                    feature_procurement=True,
                    feature_analytics=True,
                    feature_exports=True,
                    feature_audit_logs=True,
                    description="For retailers operating multi-warehouse configurations.",
                    storage_limit_gb=50,
                ),
                SubscriptionPlan(
                    plan_code="enterprise",
                    name="Enterprise",
                    price=499.0,
                    max_users=9999,
                    max_warehouses=9999,
                    max_products=9999,
                    feature_barcode=True,
                    feature_warehouses=True,
                    feature_procurement=True,
                    feature_analytics=True,
                    feature_exports=True,
                    feature_audit_logs=True,
                    description="For global logistics chains with high throughput.",
                    storage_limit_gb=200,
                ),
            ]
        )
        db.commit()
    finally:
        db.close()


def main() -> None:
    bootstrap_schema()
    seed_subscription_plans()
    seed_auth.main()
    seed_products.main()
    seed_procurement.main()
    seed_audit.main()


if __name__ == "__main__":
    main()
