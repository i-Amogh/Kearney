# backend/app/api/main.py
"""
FastAPI application for document retrieval backend.
Provides health checks, CORS support, and index management.
"""

import os
import logging
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import index classes (with graceful fallback if not available)
try:
    from app.index.index import BM25Index, BM25IndexError
    from app.index.vector_index import VectorIndex, VectorIndexError
    INDEXES_AVAILABLE = True
except ImportError:
    INDEXES_AVAILABLE = False
    BM25Index = None
    VectorIndex = None
    BM25IndexError = Exception
    VectorIndexError = Exception

# Configuration
APP_VERSION = "1.0.0"
GIT_COMMIT = os.getenv("GIT_COMMIT", "unknown")
DEFAULT_BM25_DIR = "data/index/bm25"
DEFAULT_VECTOR_DIR = "data/index/vector"

# Global state for indexes
class IndexState:
    """Manages global index state."""
    bm25_index: Optional[Any] = None
    vector_index: Optional[Any] = None
    bm25_ready: bool = False
    vector_ready: bool = False
    mismatch_detected: bool = False
    
    @classmethod
    def reset(cls):
        """Reset all state."""
        cls.bm25_index = None
        cls.vector_index = None
        cls.bm25_ready = False
        cls.vector_ready = False
        cls.mismatch_detected = False

# Pydantic models for responses
class HealthResponse(BaseModel):
    status: str
    version: str
    commit_hash: str

class IndexStatusResponse(BaseModel):
    bm25_ready: bool
    vector_ready: bool
    mismatch_detected: bool
    details: Dict[str, Any]

def check_index_compatibility(bm25_index: Optional[BM25Index], vector_index: Optional[VectorIndex]) -> bool:
    """
    Check if BM25 and vector indexes are compatible (same corpus).
    
    Compares corpus hashes if available.
    
    Args:
        bm25_index: Loaded BM25 index instance
        vector_index: Loaded Vector index instance
        
    Returns:
        True if compatible or cannot determine, False if mismatch detected
    """
    if bm25_index is None or vector_index is None:
        return True  # Cannot check if one is missing
    
    # Get corpus hashes
    bm25_hash = getattr(bm25_index, 'corpus_hash', None)
    vector_hash = getattr(vector_index, 'corpus_hash', None)
    
    if bm25_hash and vector_hash and bm25_hash != vector_hash:
        logger.critical(f"FATAL: Index Mismatch! BM25({bm25_hash}) vs Vector({vector_hash})")
        logger.info("💡 Recommendation: Run './up.sh' again to rebuild indexes.")
        return False    
    return True

def load_indexes() -> Dict[str, Any]:
    """
    Load BM25 and Vector indexes from disk.
    
    Returns:
        Dictionary with load status and any errors
    """
    result = {
        "bm25_loaded": False,
        "vector_loaded": False,
        "bm25_error": None,
        "vector_error": None,
        "mismatch_detected": False
    }
    
    if not INDEXES_AVAILABLE:
        logger.warning("Index classes not available, skipping index loading")
        return result
    
    # Load BM25 index
    try:
        bm25_idx = BM25Index(index_dir=DEFAULT_BM25_DIR)
        if bm25_idx.exists():
            bm25_idx.load()
            IndexState.bm25_index = bm25_idx
            IndexState.bm25_ready = True
            result["bm25_loaded"] = True
            logger.info(f"BM25 index loaded: {bm25_idx.stats()}")
        else:
            logger.warning(f"BM25 index not found at {DEFAULT_BM25_DIR}")
            result["bm25_error"] = "Index not found"
    except Exception as e:
        logger.error(f"Failed to load BM25 index: {e}")
        result["bm25_error"] = str(e)
        IndexState.bm25_ready = False
    
    # Load Vector index
    try:
        vector_idx = VectorIndex(index_dir=DEFAULT_VECTOR_DIR)
        if vector_idx.exists():
            vector_idx.load()
            IndexState.vector_index = vector_idx
            IndexState.vector_ready = True
            result["vector_loaded"] = True
            logger.info(f"Vector index loaded: {vector_idx.stats()}")
        else:
            logger.warning(f"Vector index not found at {DEFAULT_VECTOR_DIR}")
            result["vector_error"] = "Index not found"
    except Exception as e:
        logger.error(f"Failed to load Vector index: {e}")
        result["vector_error"] = str(e)
        IndexState.vector_ready = False
    
    # Check compatibility
    if result["bm25_loaded"] and result["vector_loaded"]:
        compatible = check_index_compatibility(
            IndexState.bm25_index, 
            IndexState.vector_index
        )
        if not compatible:
            result["mismatch_detected"] = True
            IndexState.mismatch_detected = True
    
    return result

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    
    Handles index loading on startup and cleanup on shutdown.
    """
    # Startup: Load indexes
    logger.info("Starting up FastAPI application...")
    logger.info(f"Version: {APP_VERSION}, Commit: {GIT_COMMIT[:8] if GIT_COMMIT != 'unknown' else 'unknown'}")
    
    load_result = load_indexes()
    
    # Log appropriate message based on load status
    if load_result["bm25_loaded"] and load_result["vector_loaded"]:
        if load_result["mismatch_detected"]:
            logger.warning("⚠️  Index mismatch detected between BM25 and Vector indexes")
        else:
            logger.info("✅ Indexes loaded successfully")
    elif load_result["bm25_loaded"] or load_result["vector_loaded"]:
        loaded = []
        if load_result["bm25_loaded"]:
            loaded.append("BM25")
        if load_result["vector_loaded"]:
            loaded.append("Vector")
        logger.info(f"⚠️  Partial index load: {', '.join(loaded)} loaded, others unavailable")
    else:
        logger.warning("⚠️  No indexes loaded - API will run in limited mode")
    
    yield
    
    # Shutdown: Cleanup
    logger.info("Shutting down FastAPI application...")
    IndexState.reset()

# Create FastAPI application
app = FastAPI(
    title="Document Retrieval API",
    description="API for document search using BM25 and vector similarity",
    version=APP_VERSION,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthResponse)
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint.
    
    Returns:
        Status information including version and git commit hash
    """
    return {
        "status": "ok",
        "version": APP_VERSION,
        "commit_hash": GIT_COMMIT
    }

@app.get("/health/detailed", response_model=IndexStatusResponse)
async def detailed_health() -> Dict[str, Any]:
    """
    Detailed health check including index status.
    
    Returns:
        Status of indexes and any detected issues
    """
    is_healthy = IndexState.bm25_ready and IndexState.vector_ready and not IndexState.mismatch_detected
    
    status_code = 200 if is_healthy else 503
    status_str = "OK" if is_healthy else "DEGRADED"

    return JSONResponse(
        status_code=status_code,
        content={
            "bm25_ready": IndexState.bm25_ready,
            "vector_ready": IndexState.vector_ready,
            "mismatch_detected": IndexState.mismatch_detected,
            "status": status_str,
            "details": {
                "bm25_index_dir": DEFAULT_BM25_DIR,
                "vector_index_dir": DEFAULT_VECTOR_DIR,
                "bm25_stats": IndexState.bm25_index.stats() if IndexState.bm25_index else None,
                "vector_stats": IndexState.vector_index.stats() if IndexState.vector_index else None
            }
        }
    )
        
@app.get("/")
async def root() -> Dict[str, str]:
    """Root endpoint with API information."""
    return {
        "message": "Document Retrieval API",
        "version": APP_VERSION,
        "docs": "/docs",
        "health": "/health"
    }

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)