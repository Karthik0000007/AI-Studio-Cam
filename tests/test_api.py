"""
Tests for AI Studio Cam FastAPI endpoints.

Tests cover:
- Health check endpoint
- System status endpoint
- Memory statistics endpoint
- Memory search endpoints
- Error handling
"""

import pytest
from unittest.mock import patch, MagicMock

# Add project root to path
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_memory_manager():
    """Create a mock MemoryManager."""
    mock = MagicMock()
    mock.metadata = [
        {
            "timestamp": "2024-01-01_00-00-00",
            "datetime": "2024-01-01T00:00:00",
            "snapshot": "snapshots/snap_2024-01-01_00-00-00.jpg",
            "objects": ["cat", "dog"],
        },
        {
            "timestamp": "2024-01-01_00-01-00",
            "datetime": "2024-01-01T00:01:00",
            "snapshot": "snapshots/snap_2024-01-01_00-01-00.jpg",
            "objects": ["bird"],
        },
    ]
    mock.get_memory_stats.return_value = {
        "total_snapshots": 2,
        "faiss_embeddings": 2,
        "last_snapshot": "2024-01-01_00-01-00",
        "snapshot_interval": 15,
    }
    mock.query_by_object.return_value = [
        {
            "timestamp": "2024-01-01_00-00-00",
            "datetime": "2024-01-01T00:00:00",
            "snapshot": "snapshots/snap_2024-01-01_00-00-00.jpg",
            "objects": ["cat", "dog"],
        },
    ]
    mock.query_recent.return_value = [
        {
            "timestamp": "2024-01-01_00-01-00",
            "datetime": "2024-01-01T00:01:00",
            "snapshot": "snapshots/snap_2024-01-01_00-01-00.jpg",
            "objects": ["bird"],
        },
    ]
    mock.find_last_seen_object.return_value = {
        "timestamp": "2024-01-01_00-00-00",
        "datetime": "2024-01-01T00:00:00",
        "snapshot": "snapshots/snap_2024-01-01_00-00-00.jpg",
        "objects": ["cat", "dog"],
    }
    mock.search_similar_scene.return_value = {
        "timestamp": "2024-01-01_00-00-00",
        "datetime": "2024-01-01T00:00:00",
        "snapshot": "snapshots/snap_2024-01-01_00-00-00.jpg",
        "objects": ["cat", "dog"],
    }
    return mock


def get_test_client(mock_memory_manager):
    """Create a test client with mocked memory manager."""
    # Import api module and patch memory_manager
    import api
    api.memory_manager = mock_memory_manager
    api.start_time = None

    from fastapi.testclient import TestClient
    return TestClient(api.app)


# ============================================================================
# Health & Status Endpoint Tests
# ============================================================================

class TestHealthEndpoints:
    """Tests for health and status endpoints."""

    def test_health_check(self, mock_memory_manager):
        """Test health check endpoint returns healthy status."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert data["version"] == "0.1.0"

    def test_system_status(self, mock_memory_manager):
        """Test system status endpoint."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert data["memory_loaded"] is True


# ============================================================================
# Memory Statistics Tests
# ============================================================================

class TestMemoryStats:
    """Tests for memory statistics endpoints."""

    def test_memory_stats(self, mock_memory_manager):
        """Test memory statistics endpoint."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_snapshots"] == 2
        assert data["faiss_embeddings"] == 2
        assert data["last_snapshot"] == "2024-01-01_00-01-00"
        assert data["snapshot_interval"] == 15


# ============================================================================
# Memory Search Tests
# ============================================================================

class TestMemorySearch:
    """Tests for memory search endpoints."""

    def test_get_snapshots(self, mock_memory_manager):
        """Test getting recent snapshots."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/snapshots")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    def test_get_snapshots_with_limit(self, mock_memory_manager):
        """Test getting snapshots with limit parameter."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/snapshots?limit=1")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1

    def test_get_snapshots_with_offset(self, mock_memory_manager):
        """Test getting snapshots with offset parameter."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/snapshots?offset=1")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1

    def test_search_by_object(self, mock_memory_manager):
        """Test searching snapshots by object name."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/object?object_name=cat")
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "cat"
        assert data["count"] == 1
        assert len(data["results"]) == 1

    def test_search_by_object_not_found(self, mock_memory_manager):
        """Test searching for non-existent object."""
        mock_memory_manager.query_by_object.return_value = []
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/object?object_name=unicorn")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0
        assert len(data["results"]) == 0

    def test_search_recent(self, mock_memory_manager):
        """Test searching recent snapshots."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/recent?seconds=60")
        assert response.status_code == 200
        data = response.json()
        assert "last 60 seconds" in data["query"]
        assert data["count"] == 1

    def test_search_recent_default(self, mock_memory_manager):
        """Test searching recent snapshots with default value."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/recent")
        assert response.status_code == 200
        data = response.json()
        assert "last 30 seconds" in data["query"]

    def test_search_semantic(self, mock_memory_manager):
        """Test semantic search endpoint."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/semantic?query=red%20cup")
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "red cup"
        assert data["count"] == 1

    def test_search_semantic_not_found(self, mock_memory_manager):
        """Test semantic search when no match found."""
        mock_memory_manager.search_similar_scene.return_value = None
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/semantic?query=xyz123")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0


# ============================================================================
# Last Seen Object Tests
# ============================================================================

class TestLastSeenObject:
    """Tests for last seen object endpoint."""

    def test_last_seen_found(self, mock_memory_manager):
        """Test finding when object was last seen."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/last-seen/cat")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "cat"
        assert data["found"] is True
        assert data["snapshot"] is not None

    def test_last_seen_not_found(self, mock_memory_manager):
        """Test finding non-existent object."""
        mock_memory_manager.find_last_seen_object.return_value = None
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/last-seen/unicorn")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "unicorn"
        assert data["found"] is False
        assert data["snapshot"] is None


# ============================================================================
# Clear Memory Tests
# ============================================================================

class TestClearMemory:
    """Tests for clear memory endpoint."""

    def test_clear_memory(self, mock_memory_manager):
        """Test clearing all memory."""
        client = get_test_client(mock_memory_manager)
        response = client.delete("/memory")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "cleared"
        mock_memory_manager.clear_memory.assert_called_once()


# ============================================================================
# Error Handling Tests
# ============================================================================

class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_limit_parameter(self, mock_memory_manager):
        """Test invalid limit parameter returns error."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/snapshots?limit=0")
        assert response.status_code == 422  # Validation error

    def test_limit_too_high(self, mock_memory_manager):
        """Test limit exceeding maximum returns error."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/snapshots?limit=200")
        assert response.status_code == 422  # Validation error

    def test_seconds_too_high(self, mock_memory_manager):
        """Test seconds exceeding maximum returns error."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/memory/search/recent?seconds=5000")
        assert response.status_code == 422  # Validation error


# ============================================================================
# API Documentation Tests
# ============================================================================

class TestAPIDocumentation:
    """Tests for API documentation endpoints."""

    def test_swagger_docs(self, mock_memory_manager):
        """Test Swagger UI endpoint."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema(self, mock_memory_manager):
        """Test OpenAPI schema endpoint."""
        client = get_test_client(mock_memory_manager)
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "paths" in schema
        assert "/health" in schema["paths"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
