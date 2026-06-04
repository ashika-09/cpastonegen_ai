from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.ai.dashboard_analysis import generate_dashboard_analysis
from app.ai.schemas import ChatRequest, ChatResponse
from app.ai.service import chat, stream_chat
from app.api.deps import get_current_user, require_roles
from app.core.enums import UserRole
from app.db.session import get_db
from app.models.user import User
from app.schemas.common import ApiResponse

router = APIRouter(tags=["ai-assistant"])


@router.post("/chat", response_model=ApiResponse)
def ai_chat(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    wants_stream = payload.stream or "text/event-stream" in request.headers.get("accept", "")
    if wants_stream:
        return StreamingResponse(
            stream_chat(db, current_user, message=payload.message, current_module=payload.current_module),
            media_type="text/event-stream",
        )
    result: ChatResponse = chat(db, current_user, message=payload.message, current_module=payload.current_module)
    return ApiResponse(message="AI response generated.", data=result.model_dump())


@router.post("/dashboard-analysis", response_model=ApiResponse)
def dashboard_analysis(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.RETAILER_ADMIN, UserRole.INVENTORY_MANAGER)),
):
    if current_user.tenant_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="AI dashboard analysis requires a tenant-scoped user.",
        )
    result = generate_dashboard_analysis(db, current_user)
    return ApiResponse(
        message="AI dashboard analysis generated.",
        data=result.model_dump(mode="json", by_alias=True),
    )
