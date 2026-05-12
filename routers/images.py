"""Image search endpoint: /images/search (proxy to image_service)"""

import logging

import httpx
from fastapi import APIRouter, HTTPException, Request

from services.models import ImageSearchRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/search")
async def search_images(body: ImageSearchRequest, request: Request):
    """
    Search museum exhibit images by text query.

    Proxies the request to the separate CLIP image search service
    (`image_service/`). Returns matching images as base64 with metadata.

    The image service must be running (`docker compose up` in `image_service/`).
    """
    state = request.app.state.shared

    if not state.image_service_url:
        raise HTTPException(
            status_code=503,
            detail="Image service not configured (IMAGE_SERVICE_URL not set)",
        )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{state.image_service_url}/search",
                json=body.model_dump(),
            )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Image service unreachable at {state.image_service_url}",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Image service request timed out",
        )

    if r.status_code == 404:
        return []

    if r.status_code != 200:
        logger.error(f"Image service returned {r.status_code}: {r.text[:200]}")
        raise HTTPException(
            status_code=502,
            detail=f"Image service error (status {r.status_code})",
        )

    logger.info(f"Image search: query='{body.query}', results={len(r.json())}")
    return r.json()
