"""Session endpoint: /session/create"""

from fastapi import APIRouter, Request, Form

router = APIRouter()


@router.post("/create")
async def create_session(
    request: Request,
    session_id: str = Form(...),
    audience: str = Form(default="adults"),
):
    state = request.app.state.shared
    await state.session_service.create_session(session_id, audience)
    return {"session_id": session_id, "audience": audience}
