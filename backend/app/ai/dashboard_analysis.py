from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID

from openai import OpenAI
from pydantic import ValidationError
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.ai.schemas import (
    AIDashboardAlert,
    AIDashboardAnalysisResponse,
    AIDashboardAnalyticsItem,
    AIDashboardAssistantCard,
    AIDashboardForecast,
    AIDashboardMetric,
    AIDashboardRecommendation,
    AIDashboardSupplierInsight,
)
from app.core.config import settings
from app.core.enums import PurchaseOrderStatus
from app.models.inventory_transaction import InventoryTransaction
from app.models.product import Product
from app.models.purchase_order import PurchaseOrder, PurchaseOrderItem
from app.models.supplier import Supplier
from app.models.user import User
from app.models.warehouse import Warehouse, WarehouseInventory

_CACHE_TTL = timedelta(minutes=15)
_CACHE: dict[str, tuple[datetime, AIDashboardAnalysisResponse]] = {}


def invalidate_ai_dashboard_cache(tenant_id: UUID | None) -> None:
    if tenant_id:
        _CACHE.pop(str(tenant_id), None)


def generate_dashboard_analysis(db: Session, user: User) -> AIDashboardAnalysisResponse:
    tenant_id = user.tenant_id
    if tenant_id is None:
        raise ValueError("AI dashboard analysis requires a tenant-scoped user.")

    cache_key = str(tenant_id)
    cached = _CACHE.get(cache_key)
    now = datetime.now(UTC)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1].model_copy(update={"status": "cached"})

    snapshot = _build_inventory_snapshot(db, tenant_id)
    fallback = _fallback_analysis(snapshot, unavailable=not settings.groq_configured)
    if not settings.groq_configured:
        _CACHE[cache_key] = (now, fallback)
        return fallback

    result = _call_groq(snapshot, fallback)
    _CACHE[cache_key] = (now, result)
    return result


def _build_inventory_snapshot(db: Session, tenant_id: UUID) -> dict[str, Any]:
    thirty_days_ago = datetime.now(UTC) - timedelta(days=30)
    today = date.today()

    product_stats = (
        db.query(
            func.count(Product.id).label("total_products"),
            func.coalesce(func.sum(Product.quantity), 0).label("total_units"),
            func.coalesce(func.sum(Product.quantity * func.coalesce(Product.price, 0)), 0).label("inventory_value"),
            func.coalesce(func.avg(Product.price), 0).label("average_price"),
            func.sum(case((Product.quantity <= 10, 1), else_=0)).label("low_stock"),
            func.sum(case((Product.quantity <= 0, 1), else_=0)).label("out_of_stock"),
            func.sum(case((Product.quantity >= 120, 1), else_=0)).label("overstocked"),
        )
        .filter(Product.tenant_id == tenant_id)
        .one()
    )

    movement_stats = (
        db.query(
            func.count(InventoryTransaction.id).label("transaction_count"),
            func.coalesce(
                func.sum(case((InventoryTransaction.transaction_type == "STOCK_IN", InventoryTransaction.quantity), else_=0)),
                0,
            ).label("stock_in"),
            func.coalesce(
                func.sum(case((InventoryTransaction.transaction_type == "STOCK_OUT", InventoryTransaction.quantity), else_=0)),
                0,
            ).label("stock_out"),
            func.coalesce(
                func.sum(case((InventoryTransaction.transaction_type == "ADJUSTMENT", func.abs(InventoryTransaction.quantity)), else_=0)),
                0,
            ).label("adjustments"),
            func.sum(case((InventoryTransaction.transaction_type == "ADJUSTMENT", 1), else_=0)).label("adjustment_count"),
        )
        .filter(InventoryTransaction.tenant_id == tenant_id, InventoryTransaction.created_at >= thirty_days_ago)
        .one()
    )

    po_stats = (
        db.query(
            func.count(PurchaseOrder.id).label("total_purchase_orders"),
            func.sum(case((PurchaseOrder.status == PurchaseOrderStatus.PENDING.value, 1), else_=0)).label("pending"),
            func.sum(case((PurchaseOrder.status == PurchaseOrderStatus.COMPLETED.value, 1), else_=0)).label("completed"),
            func.sum(
                case(
                    (
                        (PurchaseOrder.expected_delivery_date < today)
                        & PurchaseOrder.status.in_(
                            [
                                PurchaseOrderStatus.PENDING.value,
                                PurchaseOrderStatus.APPROVED.value,
                                PurchaseOrderStatus.PARTIALLY_RECEIVED.value,
                            ]
                        ),
                        1,
                    ),
                    else_=0,
                )
            ).label("delayed"),
        )
        .filter(PurchaseOrder.tenant_id == tenant_id)
        .one()
    )

    category_distribution = [
        {
            "category": row.category or "Uncategorized",
            "product_count": int(row.product_count or 0),
            "total_quantity": int(row.total_quantity or 0),
        }
        for row in (
            db.query(
                Product.category,
                func.count(Product.id).label("product_count"),
                func.coalesce(func.sum(Product.quantity), 0).label("total_quantity"),
            )
            .filter(Product.tenant_id == tenant_id)
            .group_by(Product.category)
            .order_by(func.count(Product.id).desc())
            .limit(8)
            .all()
        )
    ]

    top_low_stock = [
        {
            "name": product.product_name,
            "sku": product.sku,
            "quantity": product.quantity,
            "category": product.category,
        }
        for product in (
            db.query(Product)
            .filter(Product.tenant_id == tenant_id, Product.quantity <= 10)
            .order_by(Product.quantity.asc(), Product.updated_at.desc())
            .limit(8)
            .all()
        )
    ]

    top_overstocked = [
        {
            "name": product.product_name,
            "sku": product.sku,
            "quantity": product.quantity,
            "category": product.category,
        }
        for product in (
            db.query(Product)
            .filter(Product.tenant_id == tenant_id, Product.quantity >= 120)
            .order_by(Product.quantity.desc())
            .limit(8)
            .all()
        )
    ]

    supplier_stats = [
        {
            "supplier_name": row.supplier_name,
            "purchase_order_count": int(row.purchase_order_count or 0),
            "completed_orders": int(row.completed_orders or 0),
            "delayed_orders": int(row.delayed_orders or 0),
            "units_received": int(row.units_received or 0),
        }
        for row in (
            db.query(
                Supplier.name.label("supplier_name"),
                func.count(func.distinct(PurchaseOrder.id)).label("purchase_order_count"),
                func.sum(case((PurchaseOrder.status == PurchaseOrderStatus.COMPLETED.value, 1), else_=0)).label("completed_orders"),
                func.sum(
                    case(
                        (
                            (PurchaseOrder.expected_delivery_date < today)
                            & PurchaseOrder.status.in_(
                                [
                                    PurchaseOrderStatus.PENDING.value,
                                    PurchaseOrderStatus.APPROVED.value,
                                    PurchaseOrderStatus.PARTIALLY_RECEIVED.value,
                                ]
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ).label("delayed_orders"),
                func.coalesce(func.sum(PurchaseOrderItem.quantity_received), 0).label("units_received"),
            )
            .outerjoin(PurchaseOrder, PurchaseOrder.supplier_id == Supplier.id)
            .outerjoin(PurchaseOrderItem, PurchaseOrderItem.purchase_order_id == PurchaseOrder.id)
            .filter(Supplier.tenant_id == tenant_id)
            .group_by(Supplier.id, Supplier.name)
            .order_by(func.count(func.distinct(PurchaseOrder.id)).desc(), Supplier.name.asc())
            .limit(8)
            .all()
        )
    ]

    warehouse_stats = [
        {
            "name": row.name,
            "product_count": int(row.product_count or 0),
            "total_units": int(row.total_units or 0),
            "low_stock_items": int(row.low_stock_items or 0),
        }
        for row in (
            db.query(
                Warehouse.name,
                func.count(WarehouseInventory.id).label("product_count"),
                func.coalesce(func.sum(WarehouseInventory.quantity), 0).label("total_units"),
                func.sum(case((WarehouseInventory.quantity <= 10, 1), else_=0)).label("low_stock_items"),
            )
            .outerjoin(WarehouseInventory, WarehouseInventory.warehouse_id == Warehouse.id)
            .filter(Warehouse.tenant_id == tenant_id)
            .group_by(Warehouse.id, Warehouse.name)
            .order_by(func.coalesce(func.sum(WarehouseInventory.quantity), 0).desc())
            .limit(8)
            .all()
        )
    ]

    total_products = int(product_stats.total_products or 0)
    total_units = int(product_stats.total_units or 0)
    low_stock = int(product_stats.low_stock or 0)
    overstocked = int(product_stats.overstocked or 0)
    stock_out = int(movement_stats.stock_out or 0)
    stock_in = int(movement_stats.stock_in or 0)
    adjustments = int(movement_stats.adjustments or 0)
    transaction_count = int(movement_stats.transaction_count or 0)

    fulfillment_rate = _clamp(100 - round((low_stock / max(total_products, 1)) * 70), 35, 99)
    stock_accuracy = _clamp(100 - round((adjustments / max(total_units, 1)) * 100), 45, 99)
    turnover_rate = round(stock_out / max(total_units, 1), 2)
    warehouse_utilization = _clamp(round((total_units / max(total_products * 120, 1)) * 100), 0, 100)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "products": {
            "total": total_products,
            "total_units": total_units,
            "inventory_value": round(float(product_stats.inventory_value or 0), 2),
            "average_unit_value": round(float(product_stats.average_price or 0), 2),
            "low_stock": low_stock,
            "out_of_stock": int(product_stats.out_of_stock or 0),
            "dead_stock_candidates": overstocked,
            "category_distribution": category_distribution,
            "top_low_stock": top_low_stock,
            "top_overstocked": top_overstocked,
        },
        "inventory": {
            "last_30_days": {
                "transaction_count": transaction_count,
                "stock_in_units": stock_in,
                "stock_out_units": stock_out,
                "adjustment_units": adjustments,
                "adjustment_count": int(movement_stats.adjustment_count or 0),
            }
        },
        "warehouses": {
            "total": len(warehouse_stats),
            "utilization_percent": warehouse_utilization,
            "top_locations": warehouse_stats,
        },
        "suppliers": supplier_stats,
        "purchase_orders": {
            "total": int(po_stats.total_purchase_orders or 0),
            "pending": int(po_stats.pending or 0),
            "completed": int(po_stats.completed or 0),
            "delayed": int(po_stats.delayed or 0),
        },
        "metrics": {
            "turnover_rate": turnover_rate,
            "fulfillment_rate": fulfillment_rate,
            "stock_accuracy": stock_accuracy,
            "warehouse_utilization": warehouse_utilization,
            "low_stock_ratio": round(low_stock / max(total_products, 1), 3),
            "dead_stock_percentage": round((overstocked / max(total_products, 1)) * 100, 1),
        },
    }


def _fallback_analysis(snapshot: dict[str, Any], *, unavailable: bool) -> AIDashboardAnalysisResponse:
    products = snapshot["products"]
    inventory = snapshot["inventory"]["last_30_days"]
    purchase_orders = snapshot["purchase_orders"]
    metrics = snapshot["metrics"]
    suppliers = snapshot["suppliers"]

    health_score = _score_from_snapshot(snapshot)
    estimated_savings_value = round(products["inventory_value"] * min(metrics["dead_stock_percentage"], 30) / 100 * 0.18)
    estimated_savings = f"${estimated_savings_value:,}"
    low_stock = products["low_stock"]
    dead_stock = products["dead_stock_candidates"]
    delayed = purchase_orders["delayed"]

    risks = []
    if low_stock:
        risks.append(f"{low_stock} SKUs are at or below the low-stock threshold.")
    if delayed:
        risks.append(f"{delayed} purchase orders are past expected delivery.")
    if dead_stock:
        risks.append(f"{dead_stock} SKUs look overstocked and may tie up working capital.")

    opportunities = []
    if dead_stock:
        opportunities.append("Reduce overstock exposure by discounting or transferring high-quantity slow movers.")
    if low_stock:
        opportunities.append("Prioritize replenishment for critical low-stock SKUs.")
    if purchase_orders["pending"]:
        opportunities.append("Resolve pending purchase orders to improve replenishment timing.")

    summary = (
        "AI analysis temporarily unavailable. Showing data-based inventory intelligence from the latest tenant metrics."
        if unavailable
        else "Inventory analysis generated from tenant metrics, movement history, supplier activity, and purchase order status."
    )

    alerts = []
    if low_stock:
        first = products["top_low_stock"][0]["name"] if products["top_low_stock"] else "Multiple SKUs"
        alerts.append(
            AIDashboardAlert(
                title="Stock below threshold",
                detail=f"{first} and {max(low_stock - 1, 0)} other SKUs need replenishment review.",
                severity="high",
                action="Review products",
                route="/products?low_stock=true",
            )
        )
    if delayed:
        alerts.append(
            AIDashboardAlert(
                title="Supplier delay risk",
                detail=f"{delayed} purchase orders are delayed and may affect replenishment plans.",
                severity="high",
                action="Open orders",
                route="/orders",
            )
        )
    if inventory["adjustment_count"]:
        alerts.append(
            AIDashboardAlert(
                title="Inventory mismatch watch",
                detail=f"{inventory['adjustment_count']} adjustments were recorded in the last 30 days.",
                severity="medium",
                action="Audit history",
                route="/inventory/history",
            )
        )
    if dead_stock:
        alerts.append(
            AIDashboardAlert(
                title="Dead stock detected",
                detail=f"{dead_stock} SKUs exceed the overstock threshold and may need markdown or transfer action.",
                severity="medium",
                action="Analyze stock",
                route="/products",
            )
        )

    recommendations = [
        AIDashboardRecommendation(
            title="Restock priority low-stock SKUs",
            detail=f"Focus on {low_stock} low-stock SKUs using recent outbound movement and supplier availability.",
            impact="High" if low_stock else "Low",
            confidence=88 if low_stock else 61,
            savings="$8.4k" if low_stock else "$0",
            action="Create purchase order",
            route="/purchase-orders",
        ),
        AIDashboardRecommendation(
            title="Reduce slow-moving inventory exposure",
            detail=f"{dead_stock} SKUs are above the overstock threshold and may benefit from transfer, bundling, or discounting.",
            impact="Medium" if dead_stock else "Low",
            confidence=83 if dead_stock else 58,
            savings=estimated_savings,
            action="Review inventory",
            route="/products",
        ),
        AIDashboardRecommendation(
            title="Inventory forecast risk",
            detail=f"Recent outbound volume is {inventory['stock_out_units']} units against {products['total_units']} units currently on hand.",
            impact="Medium" if metrics["turnover_rate"] > 0.1 else "Low",
            confidence=79,
            savings="$5.2k" if metrics["turnover_rate"] > 0.1 else "$1.1k",
            action="Open forecast",
            route="/dashboard",
        ),
        AIDashboardRecommendation(
            title="Supplier performance issue",
            detail=f"{delayed} delayed purchase orders are currently affecting supplier reliability.",
            impact="High" if delayed else "Low",
            confidence=81 if delayed else 64,
            savings="$6.7k" if delayed else "$0",
            action="Review suppliers",
            route="/suppliers",
        ),
    ]

    supplier_insights = [_supplier_insight(row) for row in suppliers]
    expected_demand = max(inventory["stock_out_units"], round(products["total_units"] * 0.08))
    expected_revenue = round(expected_demand * products["average_unit_value"])

    return AIDashboardAnalysisResponse(
        healthScore=health_score,
        summary=summary,
        risks=risks,
        opportunities=opportunities,
        estimatedSavings=estimated_savings,
        aiConfidence=0 if unavailable else 86,
        assistantCards=[
            AIDashboardAssistantCard(
                label="Insights",
                value=f"{len(risks) + len(opportunities)} live",
                text=summary,
                trend="Live tenant metrics",
            ),
            AIDashboardAssistantCard(
                label="Recommendations",
                value=str(len(recommendations)),
                text="Recommendations are based on low-stock, overstock, supplier, and movement signals.",
                trend=f"{estimated_savings} estimated savings",
            ),
            AIDashboardAssistantCard(
                label="Warnings",
                value=str(len(alerts)),
                text="Only active inventory risks are shown in the alert center.",
                trend="Realtime cache aware",
            ),
            AIDashboardAssistantCard(
                label="Opportunities",
                value=str(len(opportunities)),
                text="Operational improvements are derived from stocked quantities, orders, and supplier performance.",
                trend="Next 30 days",
            ),
        ],
        alerts=alerts,
        recommendations=recommendations,
        supplierInsights=supplier_insights,
        forecast=AIDashboardForecast(
            expected_demand=f"{expected_demand:,} units",
            expected_revenue=f"${expected_revenue:,}",
            shortages=f"{low_stock} SKUs",
            overstock=f"{metrics['dead_stock_percentage']}%",
            confidence=79 if inventory["transaction_count"] else 52,
            explanation="Forecast uses last-30-day outbound movement, current stock pressure, and purchase order status.",
        ),
        healthMetrics=[
            AIDashboardMetric(name="Stock coverage", score=100 - round(metrics["low_stock_ratio"] * 100), detail=f"{low_stock} low-stock SKUs"),
            AIDashboardMetric(name="Fulfillment readiness", score=metrics["fulfillment_rate"], detail=f"{purchase_orders['pending']} pending orders"),
            AIDashboardMetric(name="Stock accuracy", score=metrics["stock_accuracy"], detail=f"{inventory['adjustment_count']} adjustments"),
            AIDashboardMetric(name="Warehouse balance", score=metrics["warehouse_utilization"], detail=f"{snapshot['warehouses']['total']} warehouses tracked"),
        ],
        analytics=[
            AIDashboardAnalyticsItem(label="Inventory Value", value=f"${round(products['inventory_value']):,}", trend="+ live", tone="positive"),
            AIDashboardAnalyticsItem(label="Turnover Rate", value=f"{metrics['turnover_rate']}x", trend="30 days", tone="neutral"),
            AIDashboardAnalyticsItem(label="Fulfillment", value=f"{metrics['fulfillment_rate']}%", trend="tenant KPI", tone="positive"),
            AIDashboardAnalyticsItem(label="Stock Accuracy", value=f"{metrics['stock_accuracy']}%", trend="adjustment based", tone="positive"),
        ],
        unavailable=unavailable,
        status="fallback" if unavailable else "fresh",
        generatedAt=snapshot["generated_at"],
    )


def _call_groq(snapshot: dict[str, Any], fallback: AIDashboardAnalysisResponse) -> AIDashboardAnalysisResponse:
    prompt = (
        "You are an inventory optimization consultant.\n"
        "Analyze the provided inventory summary and return valid JSON only.\n"
        "Base every conclusion on supplied data. Do not invent metrics.\n"
        "Required JSON keys: healthScore, summary, risks, alerts, opportunities, "
        "recommendations, supplierInsights, forecast, estimatedSavings, aiConfidence, "
        "assistantCards, healthMetrics, analytics.\n"
        "Recommendation objects need title, detail, confidence, impact, savings, action, route.\n"
        "Alert objects need title, detail, severity, action, route.\n"
        "Supplier insight objects need supplier_name, purchase_order_count, units_received, score, delay_rate, fulfillment_rate.\n"
        "Forecast needs expected_demand, expected_revenue, shortages, overstock, confidence, explanation.\n"
        f"Inventory summary JSON:\n{json.dumps(snapshot, default=str)}"
    )
    client = OpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url)
    last_error: Exception | None = None
    for model in (settings.groq_model, settings.groq_fallback_model):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Return only JSON that matches the requested dashboard shape."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return _merge_ai_result(json.loads(_extract_json(content)), fallback)
        except Exception as exc:
            last_error = exc
            continue

    result = fallback.model_copy(
        update={
            "unavailable": True,
            "status": "fallback",
            "summary": "AI analysis temporarily unavailable. Showing data-based inventory intelligence from the latest tenant metrics.",
        }
    )
    if last_error:
        return result
    return result


def _merge_ai_result(raw: dict[str, Any], fallback: AIDashboardAnalysisResponse) -> AIDashboardAnalysisResponse:
    base = fallback.model_dump(mode="json", by_alias=True)
    base.update({key: value for key, value in raw.items() if value is not None})
    base["healthScore"] = _clamp(int(base.get("healthScore") or fallback.health_score), 0, 100)
    base["aiConfidence"] = _clamp(int(base.get("aiConfidence") or 88), 0, 100)
    base["unavailable"] = False
    base["status"] = "fresh"
    try:
        return AIDashboardAnalysisResponse.model_validate(base)
    except ValidationError:
        return fallback


def _extract_json(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        return stripped[start : end + 1]
    return stripped


def _score_from_snapshot(snapshot: dict[str, Any]) -> int:
    metrics = snapshot["metrics"]
    score = 96
    score -= round(metrics["low_stock_ratio"] * 45)
    score -= round(metrics["dead_stock_percentage"] * 0.35)
    score -= max(0, 85 - metrics["stock_accuracy"]) // 2
    score -= max(0, 80 - metrics["fulfillment_rate"]) // 2
    score += min(5, round(metrics["warehouse_utilization"] / 20))
    return _clamp(score, 35, 98)


def _supplier_insight(row: dict[str, Any]) -> AIDashboardSupplierInsight:
    orders = max(row["purchase_order_count"], 1)
    delay_rate = round((row["delayed_orders"] / orders) * 100)
    fulfillment_rate = round((row["completed_orders"] / orders) * 100)
    score = _clamp(100 - delay_rate + round(fulfillment_rate * 0.2), 0, 100)
    return AIDashboardSupplierInsight(
        supplier_name=row["supplier_name"],
        purchase_order_count=row["purchase_order_count"],
        units_received=row["units_received"],
        score=score,
        delay_rate=delay_rate,
        fulfillment_rate=fulfillment_rate,
    )


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, int(value)))
