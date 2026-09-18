"""
AI Studio Cam API

RESTful API for programmatic access to AI Studio Cam functionality.
Provides endpoints for memory queries, system status, and configuration.
"""

import os
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.memory_manager import MemoryManager
from core.camera_handler import CameraHandler


# ============================================================================
# Pydantic Models
# ============================================================================

class SnapshotResponse(BaseModel):
    """Response model for a snapshot entry."""
    timestamp: str
    datetime: str
    snapshot: str
    objects: List[str]


class MemoryStatsResponse(BaseModel):
    """Response model for memory statistics."""
    total_snapshots: int
    faiss_embeddings: int
    last_snapshot: Optional[str]
    snapshot_interval: int


class SearchResponse(BaseModel):
    """Response model for search results."""
    query: str
    results: List[SnapshotResponse]
    count: int


class SystemStatusResponse(BaseModel):
    """Response model for system status."""
    status: str
    active_model: str
    camera_connected: bool
    memory_loaded: bool
    uptime: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: str
    version: str = "0.1.0"


# ============================================================================
# FastAPI Application
# ============================================================================

# Global instances
memory_manager: Optional[MemoryManager] = None
camera_handler: Optional[CameraHandler] = None
start_time: Optional[datetime] = None


# ============================================================================
# Lifespan Event Handler
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    global memory_manager, start_time

    start_time = datetime.now(timezone.utc)

    try:
        memory_manager = MemoryManager()
    except Exception as e:
        # Log but don't fail - API can still work without memory
        logging.warning(f"MemoryManager initialization failed: {e}")

    yield

    # Shutdown
    if memory_manager:
        try:
            memory_manager.save_all_memory()
        except Exception:
            pass


app = FastAPI(
    title="AI Studio Cam API",
    description="RESTful API for AI Studio Cam - Real-time AI-powered memory system",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Health & Status Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/status", response_model=SystemStatusResponse, tags=["System"])
async def system_status():
    """Get system status."""
    camera_connected = camera_handler is not None and camera_handler.is_opened() if camera_handler else False
    memory_loaded = memory_manager is not None

    uptime = None
    if start_time:
        delta = datetime.now(timezone.utc) - start_time
        uptime = str(delta).split(".")[0]  # Remove microseconds

    return SystemStatusResponse(
        status="running",
        active_model="yolo",  # Default, would need to be tracked
        camera_connected=camera_connected,
        memory_loaded=memory_loaded,
        uptime=uptime,
    )


# ============================================================================
# Memory Endpoints
# ============================================================================

@app.get("/memory/stats", response_model=MemoryStatsResponse, tags=["Memory"])
async def memory_stats():
    """Get memory statistics."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    stats = memory_manager.get_memory_stats()
    return MemoryStatsResponse(**stats)


@app.get("/memory/snapshots", response_model=List[SnapshotResponse], tags=["Memory"])
async def get_snapshots(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Get recent snapshots."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    if not memory_manager.metadata:
        return []

    # Apply pagination
    snapshots = memory_manager.metadata[offset : offset + limit]
    return [SnapshotResponse(**s) for s in snapshots]


@app.get("/memory/search/object", response_model=SearchResponse, tags=["Memory"])
async def search_by_object(
    object_name: str = Query(..., description="Object name to search for"),
):
    """Search snapshots by object name."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    results = memory_manager.query_by_object(object_name)
    return SearchResponse(
        query=object_name,
        results=[SnapshotResponse(**r) for r in results],
        count=len(results),
    )


@app.get("/memory/search/recent", response_model=SearchResponse, tags=["Memory"])
async def search_recent(
    seconds: int = Query(default=30, ge=1, le=3600),
):
    """Search recent snapshots within time window."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    results = memory_manager.query_recent(seconds=seconds)
    return SearchResponse(
        query=f"last {seconds} seconds",
        results=[SnapshotResponse(**r) for r in results],
        count=len(results),
    )


@app.get("/memory/search/semantic", response_model=SearchResponse, tags=["Memory"])
async def search_semantic(
    query: str = Query(..., description="Semantic search query"),
):
    """Semantic search using CLIP text embeddings."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    result = memory_manager.search_similar_scene(query)
    if result:
        return SearchResponse(
            query=query,
            results=[SnapshotResponse(**result)],
            count=1,
        )
    return SearchResponse(query=query, results=[], count=0)


@app.get("/memory/last-seen/{object_name}", tags=["Memory"])
async def last_seen_object(object_name: str):
    """Find when an object was last seen."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    result = memory_manager.find_last_seen_object(object_name)
    if result:
        return {"object": object_name, "found": True, "snapshot": result}
    return {"object": object_name, "found": False, "snapshot": None}


@app.delete("/memory", tags=["Memory"])
async def clear_memory():
    """Clear all memory data."""
    if not memory_manager:
        raise HTTPException(status_code=503, detail="Memory manager not initialized")

    memory_manager.clear_memory()
    return {"status": "cleared"}


# ============================================================================
# Run Configuration
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
