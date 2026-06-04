from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str | None = None
    current_module: str | None = None
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    ui_intent: dict | None = None


class ToolResult(BaseModel):
    name: str
    allowed: bool
    source: str
    data: list[dict] | dict
    message: str | None = None


class AIDashboardAssistantCard(BaseModel):
    label: str
    value: str
    text: str
    trend: str


class AIDashboardAlert(BaseModel):
    title: str
    detail: str
    severity: str = "medium"
    action: str
    route: str | None = None


class AIDashboardRecommendation(BaseModel):
    title: str
    detail: str
    impact: str
    confidence: int = Field(ge=0, le=100)
    savings: str
    action: str
    route: str | None = None


class AIDashboardSupplierInsight(BaseModel):
    supplier_name: str
    purchase_order_count: int = 0
    units_received: int = 0
    score: int = Field(default=0, ge=0, le=100)
    delay_rate: int = Field(default=0, ge=0, le=100)
    fulfillment_rate: int = Field(default=0, ge=0, le=100)


class AIDashboardForecast(BaseModel):
    expected_demand: str
    expected_revenue: str
    shortages: str
    overstock: str
    confidence: int = Field(default=0, ge=0, le=100)
    explanation: str


class AIDashboardMetric(BaseModel):
    name: str
    score: int = Field(ge=0, le=100)
    detail: str


class AIDashboardAnalyticsItem(BaseModel):
    label: str
    value: str
    trend: str
    tone: str = "neutral"


class AIDashboardAnalysisResponse(BaseModel):
    health_score: int = Field(ge=0, le=100, alias="healthScore")
    summary: str
    risks: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    estimated_savings: str = Field(default="$0", alias="estimatedSavings")
    ai_confidence: int = Field(default=0, ge=0, le=100, alias="aiConfidence")
    assistant_cards: list[AIDashboardAssistantCard] = Field(default_factory=list, alias="assistantCards")
    alerts: list[AIDashboardAlert] = Field(default_factory=list)
    recommendations: list[AIDashboardRecommendation] = Field(default_factory=list)
    supplier_insights: list[AIDashboardSupplierInsight] = Field(default_factory=list, alias="supplierInsights")
    forecast: AIDashboardForecast
    health_metrics: list[AIDashboardMetric] = Field(default_factory=list, alias="healthMetrics")
    analytics: list[AIDashboardAnalyticsItem] = Field(default_factory=list)
    unavailable: bool = False
    status: str = "fresh"
    generated_at: str = Field(alias="generatedAt")

    model_config = {"populate_by_name": True}
