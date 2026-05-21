"""Artifact ingestion API — upload and retrieve run artifacts."""

from typing import Dict
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request

# Maximum allowed upload body size: 10 MiB
MAX_ARTIFACT_BODY_SIZE = 10 * 1024 * 1024  # bytes

router = APIRouter()

# In-memory artifact store keyed by artifact_id
_artifact_store: Dict[str, Dict] = {}


def validate_artifact_upload(request: Request) -> None:
    """Shared guard — must be called as the FIRST action in every upload handler,
    before any store lookup or state mutation.

    Checks Content-Length early so the body is never read for requests that are
    already known to exceed the size limit.
    """
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_ARTIFACT_BODY_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Request body exceeds the maximum allowed size "
                        f"of {MAX_ARTIFACT_BODY_SIZE} bytes"
                    ),
                )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header")


async def _read_validated_body(request: Request) -> bytes:
    """Read the request body and enforce the size limit a second time.

    Catches uploads that omit or spoof the Content-Length header.
    """
    body = await request.body()
    if len(body) > MAX_ARTIFACT_BODY_SIZE:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Request body exceeds the maximum allowed size "
                f"of {MAX_ARTIFACT_BODY_SIZE} bytes"
            ),
        )
    return body


@router.post("/artifacts/{run_id}", status_code=201)
async def upload_artifact(run_id: str, request: Request):
    # Validate inputs before any lookup or state mutation (issue #1542)
    validate_artifact_upload(request)
    body = await _read_validated_body(request)

    artifact_id = str(uuid4())
    _artifact_store[artifact_id] = {
        "artifact_id": artifact_id,
        "run_id": run_id,
        "size": len(body),
        "content": body,
    }
    return {"artifact_id": artifact_id, "run_id": run_id, "size": len(body)}


@router.get("/artifacts/{artifact_id}")
async def get_artifact(artifact_id: str):
    artifact = _artifact_store.get(artifact_id)
    if not artifact:
        raise HTTPException(status_code=404, detail="Artifact not found")
    return {
        "artifact_id": artifact["artifact_id"],
        "run_id": artifact["run_id"],
        "size": artifact["size"],
    }


@router.delete("/artifacts/{artifact_id}", status_code=204)
async def delete_artifact(artifact_id: str):
    if artifact_id not in _artifact_store:
        raise HTTPException(status_code=404, detail="Artifact not found")
    del _artifact_store[artifact_id]
