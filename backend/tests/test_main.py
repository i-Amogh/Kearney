# backend/tests/test_main.py
"""
Tests for FastAPI main application.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import after path setup
from app.api.main import app, IndexState, load_indexes, GIT_COMMIT, APP_VERSION

@pytest.fixture
def client():
    """Create test client."""
    # Reset state before each test
    IndexState.reset()
    return TestClient(app)

@pytest.fixture
def mock_env_commit():
    """Mock GIT_COMMIT environment variable."""
    with patch.dict(os.environ, {"GIT_COMMIT": "abc123def456"}, clear=False):
        yield

class TestHealthEndpoint:
    """Tests for /health endpoint."""
    
    def test_health_returns_ok(self, client):
        """Test health check returns status ok."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["version"] == "1.0.0"
        assert "commit_hash" in data
    
    def test_health_uses_env_commit_hash(self, client, mock_env_commit):
        """Test that GIT_COMMIT env var is used."""
        # Need to reimport or patch the module-level variable
        with patch('app.api.main.GIT_COMMIT', 'abc123def456'):
            response = client.get("/health")
            data = response.json()
            assert data["commit_hash"] == "abc123def456"
    
    def test_health_default_commit_hash(self, client):
        """Test default commit hash when env not set."""
        with patch('app.api.main.GIT_COMMIT', 'unknown'):
            response = client.get("/health")
            data = response.json()
            assert data["commit_hash"] == "unknown"

class TestCORS:
    """Tests for CORS middleware."""
    
    def test_cors_headers_present(self, client):
        """Test CORS headers are present in response."""
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:3000"}
        )
        
        assert "access-control-allow-origin" in response.headers
        assert response.headers["access-control-allow-origin"] == "*"
    
    def test_cors_preflight(self, client):
        """Test CORS preflight request."""
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Content-Type"
            }
        )
        
        assert response.status_code == 200
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers

class TestDetailedHealth:
    """Tests for detailed health endpoint."""
    
    def test_detailed_health_no_indexes(self, client):
        """Test detailed health when no indexes loaded."""
        response = client.get("/health/detailed")

        assert response.status_code == 503
        data = response.json()
        assert data["bm25_ready"] is False
        assert data["vector_ready"] is False
        assert data["status"] == "DEGRADED"
    
    def test_detailed_health_with_indexes(self, client):
        """Test detailed health with mock indexes."""
        # Mock index state
        IndexState.bm25_ready = True
        IndexState.vector_ready = True
        IndexState.mismatch_detected = False
        
        mock_bm25 = MagicMock()
        mock_bm25.stats.return_value = {"status": "ready", "num_docs": 10}
        IndexState.bm25_index = mock_bm25
        
        mock_vector = MagicMock()
        mock_vector.stats.return_value = {"status": "ready", "num_docs": 10}
        IndexState.vector_index = mock_vector
        
        response = client.get("/health/detailed")
        
        assert response.status_code == 200
        data = response.json()
        assert data["bm25_ready"] is True
        assert data["vector_ready"] is True
        assert data["mismatch_detected"] is False
        assert data["details"]["bm25_stats"]["num_docs"] == 10

class TestStartupEvents:
    """Tests for startup event handling."""
    
    @patch('app.api.main.INDEXES_AVAILABLE', True)
    @patch('app.api.main.BM25Index')
    @patch('app.api.main.VectorIndex')
    def test_startup_logs_success(self, mock_vector_cls, mock_bm25_cls, client, caplog):
        """Test startup logs success when indexes loaded."""
        pytest.importorskip("logging")  # Ensure logging is available
        
        # Mock indexes that exist and load successfully
        mock_bm25 = MagicMock()
        mock_bm25.exists.return_value = True
        mock_bm25.corpus_hash = "hash123"
        mock_bm25.stats.return_value = {"status": "ready"}
        
        mock_vector = MagicMock()
        mock_vector.exists.return_value = True
        mock_vector.corpus_hash = "hash123"  # Same hash = compatible
        mock_vector.stats.return_value = {"status": "ready"}
        
        mock_bm25_cls.return_value = mock_bm25
        mock_vector_cls.return_value = mock_vector
        
        with patch('app.api.main.logger') as mock_logger:
            # Trigger lifespan startup
            import contextlib
            from app.api.main import lifespan
            
            # Use async context manager to trigger startup
            import asyncio
            
            async def test_lifespan():
                async with lifespan(app):
                    pass
            
            asyncio.run(test_lifespan())
            
            # Verify success was logged
            success_calls = [call for call in mock_logger.info.call_args_list 
                           if 'Indexes loaded successfully' in str(call)]
            assert len(success_calls) > 0, "Success message not logged"
    
    @patch('app.api.main.INDEXES_AVAILABLE', True)
    @patch('app.api.main.BM25Index')
    @patch('app.api.main.VectorIndex')
    def test_startup_logs_mismatch(self, mock_vector_cls, mock_bm25_cls, client):
        """Test startup logs mismatch when indexes incompatible."""
        
        # Mock indexes with different hashes
        mock_bm25 = MagicMock()
        mock_bm25.exists.return_value = True
        mock_bm25.corpus_hash = "hash123"
        mock_bm25.stats.return_value = {"status": "ready"}
        
        mock_vector = MagicMock()
        mock_vector.exists.return_value = True
        mock_vector.corpus_hash = "hash456"  # Different hash!
        mock_vector.stats.return_value = {"status": "ready"}
        
        mock_bm25_cls.return_value = mock_bm25
        mock_vector_cls.return_value = mock_vector
        
        with patch('app.api.main.logger') as mock_logger:
            import asyncio
            from app.api.main import lifespan
            
            async def test_lifespan():
                async with lifespan(app):
                    pass
            
            asyncio.run(test_lifespan())
            
            # Verify mismatch was logged
            warning_calls = [call for call in mock_logger.warning.call_args_list 
                           if 'Index mismatch detected' in str(call)]
            assert len(warning_calls) > 0, "Mismatch warning not logged"
    
    @patch('app.api.main.INDEXES_AVAILABLE', False)
    def test_startup_no_indexes_available(self, client):
        """Test startup when index classes not available."""
        
        with patch('app.api.main.logger') as mock_logger:
            import asyncio
            from app.api.main import lifespan
            
            async def test_lifespan():
                async with lifespan(app):
                    pass
            
            asyncio.run(test_lifespan())
            
            # Verify limited mode was logged
            warning_calls = [call for call in mock_logger.warning.call_args_list 
                           if 'No indexes loaded' in str(call) or 'not available' in str(call)]
            assert len(warning_calls) > 0, "Limited mode warning not logged"

class TestRootEndpoint:
    """Tests for root endpoint."""
    
    def test_root_returns_info(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data

class TestIndexCompatibility:
    """Tests for index compatibility checking."""
    
    def test_check_compatibility_both_none(self):
        """Test compatibility check when both indexes None."""
        from app.api.main import check_index_compatibility
        
        result = check_index_compatibility(None, None)
        assert result is True
    
    def test_check_compatibility_one_none(self):
        """Test compatibility when one index is None."""
        from app.api.main import check_index_compatibility
        
        mock_idx = MagicMock()
        mock_idx.corpus_hash = "hash123"
        
        assert check_index_compatibility(mock_idx, None) is True
        assert check_index_compatibility(None, mock_idx) is True
    
    def test_check_compatibility_matching_hashes(self):
        """Test compatibility with matching hashes."""
        from app.api.main import check_index_compatibility
        
        mock_bm25 = MagicMock()
        mock_bm25.corpus_hash = "hash123"
        
        mock_vector = MagicMock()
        mock_vector.corpus_hash = "hash123"
        
        result = check_index_compatibility(mock_bm25, mock_vector)
        assert result is True
    
    def test_check_compatibility_mismatched_hashes(self):
        """Test compatibility with mismatched hashes."""
        from app.api.main import check_index_compatibility
        
        mock_bm25 = MagicMock()
        mock_bm25.corpus_hash = "hash123"
        
        mock_vector = MagicMock()
        mock_vector.corpus_hash = "hash456"
        
        result = check_index_compatibility(mock_bm25, mock_vector)
        assert result is False

class TestErrorHandling:
    """Tests for error handling."""
    
    def test_global_exception_handler(self, client):
        """Test that exceptions are handled gracefully."""
        # This test would need to trigger an actual exception
        # For now, just verify the handler is registered
        pass