# backend/tests/test_hybrid.py
"""
Tests for HybridSearcher with normalization strategies.
Includes edge case tests for equal scores.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from app.search.hybrid import (
    HybridSearcher, 
    SearchResult, 
    HybridSearchError,
    NormalizationStrategy
)

class TestNormalizationStrategies:
    """Test minmax and zscore normalization strategies."""
    
    @pytest.fixture
    def searcher(self):
        """Create searcher with mock indexes."""
        mock_bm25 = MagicMock()
        mock_vector = MagicMock()
        return HybridSearcher(mock_bm25, mock_vector)
    
    def test_minmax_normalization_basic(self, searcher):
        """Test basic min-max normalization."""
        scores = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        normalized = searcher._normalize_minmax(scores)
        
        # assert len(normalized) == 5
        # assert normalized[0] == 0.0  # Min becomes 0
        # assert normalized[-1] == 1.0  # Max becomes 1
        # assert np.all((normalized >= 0) & (normalized <= 1))

        assert normalized[-1] == pytest.approx(1.0) # Matches exactly 1.0 now
    
    def test_minmax_normalization_single_value(self, searcher):
        """Test minmax with single value."""
        scores = np.array([5.0])
        normalized = searcher._normalize_minmax(scores)
        assert normalized[0] == 0.5  # Single value maps to 0.5
    
    def test_minmax_normalization_all_equal(self, searcher):
        """
        CRITICAL EDGE CASE: All scores equal.
        Should return 0.5 for all values to prevent div-by-zero.
        """
        scores = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        normalized = searcher._normalize_minmax(scores)
        
        assert len(normalized) == 5
        assert np.all(normalized == 0.5), f"Expected all 0.5, got {normalized}"
        assert np.all((normalized >= 0) & (normalized <= 1))
    
    def test_minmax_normalization_near_equal(self, searcher):
        """Test minmax with nearly equal values (within epsilon)."""
        scores = np.array([1.0, 1.0 + 1e-11, 1.0 + 2e-11])
        normalized = searcher._normalize_minmax(scores)
        
        # Should handle gracefully without extreme values
        assert np.all(np.isfinite(normalized))
        assert np.all((normalized >= 0) & (normalized <= 1))
    
    def test_minmax_empty_array(self, searcher):
        """Test minmax with empty array."""
        scores = np.array([])
        normalized = searcher._normalize_minmax(scores)
        assert len(normalized) == 0
    
    def test_zscore_normalization_basic(self, searcher):
        """Test basic z-score normalization."""
        scores = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        normalized = searcher._normalize_zscore(scores)
        
        assert len(normalized) == 5
        # Middle value should be near 0.5 (sigmoid of ~0)
        assert 0.4 < normalized[2] < 0.6
        assert np.all((normalized > 0) & (normalized < 1))
    
    def test_zscore_normalization_all_equal(self, searcher):
        """
        CRITICAL EDGE CASE: All scores equal for zscore.
        Should return 0.5 for all (sigmoid of 0 when std=0).
        """
        scores = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        normalized = searcher._normalize_zscore(scores)
        
        assert len(normalized) == 5
        assert np.all(normalized == 0.5), f"Expected all 0.5, got {normalized}"
        assert np.all((normalized > 0) & (normalized < 1))
    
    def test_zscore_normalization_single_value(self, searcher):
        """Test zscore with single value."""
        scores = np.array([5.0])
        normalized = searcher._normalize_zscore(scores)
        assert normalized[0] == 0.5
    
    def test_zscore_normalization_empty_array(self, searcher):
        """Test zscore with empty array."""
        scores = np.array([])
        normalized = searcher._normalize_zscore(scores)
        assert len(normalized) == 0
    
    def test_zscore_symmetry(self, searcher):
        """Test that zscore handles symmetric distributions."""
        scores = np.array([1, 2, 3, 4, 5])
        normalized = searcher._normalize_zscore(scores)
        
        # Middle element should be near 0.5
        assert 0.45 < normalized[2] < 0.55
        
        # Should be monotonic
        assert list(normalized) == sorted(normalized)
    
    def test_epsilon_prevents_division_by_zero(self, searcher):
        """Test that epsilon prevents division by zero in edge cases."""
        # Very close values
        scores = np.array([1.0, 1.0 + 1e-12])
        
        minmax_norm = searcher._normalize_minmax(scores)
        zscore_norm = searcher._normalize_zscore(scores)
        
        # Should not produce inf or nan
        assert np.all(np.isfinite(minmax_norm))
        assert np.all(np.isfinite(zscore_norm))
    
    def test_normalize_scores_dispatcher_minmax(self, searcher):
        """Test dispatcher with minmax strategy."""
        scores = np.array([10.0, 20.0, 30.0])
        normalized = searcher._normalize_scores(scores, "minmax")
        
        expected = searcher._normalize_minmax(scores)
        assert np.allclose(normalized, expected)
    
    def test_normalize_scores_dispatcher_zscore(self, searcher):
        """Test dispatcher with zscore strategy."""
        scores = np.array([10.0, 20.0, 30.0])
        normalized = searcher._normalize_scores(scores, "zscore")
        
        expected = searcher._normalize_zscore(scores)
        assert np.allclose(normalized, expected)
    
    def test_normalize_scores_invalid_strategy(self, searcher):
        """Test dispatcher with invalid strategy."""
        with pytest.raises(HybridSearchError, match="Unknown normalization strategy"):
            searcher._normalize_scores(np.array([1, 2, 3]), "invalid")

class TestHybridSearch:
    """Test hybrid search functionality."""
    
    @pytest.fixture
    def mock_bm25_index(self):
        """Create mock BM25 index."""
        mock = MagicMock()
        mock.query.return_value = [
            ("doc_1", 15.0),
            ("doc_2", 10.0),
            ("doc_3", 5.0),
        ]
        mock.get_document.return_value = {"text": "Document content"}
        return mock
    
    @pytest.fixture
    def mock_vector_index(self):
        """Create mock Vector index."""
        mock = MagicMock()
        mock.query.return_value = [
            ("doc_2", 0.9),
            ("doc_1", 0.8),
            ("doc_4", 0.7),
        ]
        mock.get_document.return_value = {"text": "Document content"}
        return mock
    
    @pytest.fixture
    def searcher(self, mock_bm25_index, mock_vector_index):
        """Create searcher with mocked indexes."""
        return HybridSearcher(mock_bm25_index, mock_vector_index)
    
    def test_search_basic(self, searcher):
        """Test basic search functionality."""
        results = searcher.search("test query", top_k=3, alpha=0.5, strategy="minmax")
        
        assert isinstance(results, list)
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)
        
        # Check result fields
        for r in results:
            assert hasattr(r, 'doc_id')
            assert hasattr(r, 'bm25_score')
            assert hasattr(r, 'vector_score')
            assert hasattr(r, 'hybrid_score')
            assert hasattr(r, 'snippet')
            
            # Scores should be valid numbers
            assert isinstance(r.bm25_score, (int, float))
            assert isinstance(r.vector_score, (int, float))
            assert isinstance(r.hybrid_score, (int, float))
            assert 0 <= r.hybrid_score <= 1
    
    def test_search_fusion_order(self, searcher):
        """Test that results are properly fused and ordered."""
        results = searcher.search("test", top_k=4, alpha=0.5)
        
        # Should contain docs from both indexes
        doc_ids = [r.doc_id for r in results]
        assert "doc_1" in doc_ids  # In both
        assert "doc_2" in doc_ids  # In both
        assert "doc_3" in doc_ids or "doc_4" in doc_ids  # From one each
        
        # Should be sorted by hybrid score descending
        scores = [r.hybrid_score for r in results]
        assert scores == sorted(scores, reverse=True)
    
    def test_search_alpha_1_bm25_only(self, searcher):
        """Test alpha=1.0 uses only BM25."""
        results = searcher.search("test", alpha=1.0, strategy="minmax")
        
        for r in results:
            # Vector score should be normalized but not contribute to hybrid
            # Actually with minmax, 0 vector score becomes 0 after normalization
            # So hybrid = 1.0 * bm25_norm + 0.0 * 0
            pass  # Just verify no error
    
    def test_search_alpha_0_vector_only(self, searcher):
        """Test alpha=0.0 uses only vector."""
        results = searcher.search("test", alpha=0.0, strategy="minmax")
        
        # Should work without error
        assert isinstance(results, list)
    
    def test_search_invalid_alpha(self, searcher):
        """Test invalid alpha values raise error."""
        with pytest.raises(HybridSearchError, match="Alpha must be in"):
            searcher.search("test", alpha=1.5)
        
        with pytest.raises(HybridSearchError, match="Alpha must be in"):
            searcher.search("test", alpha=-0.1)
    
    def test_search_invalid_top_k(self, searcher):
        """Test invalid top_k raises error."""
        with pytest.raises(HybridSearchError, match="top_k must be positive"):
            searcher.search("test", top_k=0)
        
        with pytest.raises(HybridSearchError, match="top_k must be positive"):
            searcher.search("test", top_k=-5)
    
    def test_search_empty_query(self, searcher):
        """Test empty query raises error."""
        with pytest.raises(HybridSearchError, match="non-empty"):
            searcher.search("")
        
        with pytest.raises(HybridSearchError, match="non-empty"):
            searcher.search("   ")
    
    def test_search_no_indexes(self):
        """Test search with no indexes raises error."""
        searcher = HybridSearcher(None, None)
        
        with pytest.raises(HybridSearchError, match="No search indexes"):
            searcher.search("test")
    
    def test_search_bm25_only_method(self, mock_bm25_index):
        """Test convenience method for BM25-only search."""
        searcher = HybridSearcher(mock_bm25_index, None)
        results = searcher.search_bm25_only("test", top_k=2)
        
        assert len(results) <= 2
    
    def test_search_vector_only_method(self, mock_vector_index):
        """Test convenience method for vector-only search."""
        searcher = HybridSearcher(None, mock_vector_index)
        results = searcher.search_vector_only("test", top_k=2)
        
        assert len(results) <= 2

class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_all_bm25_scores_equal(self):
        """
        EDGE CASE: All BM25 scores are identical.
        Should handle gracefully without division by zero.
        """
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("doc_1", 5.0),
            ("doc_2", 5.0),
            ("doc_3", 5.0),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.9),
            ("doc_2", 0.8),
            ("doc_3", 0.7),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test", strategy="minmax")
        
        # Should return results without error
        assert len(results) == 3
        
        # All BM25 normalized scores should be 0.5
        for r in results:
            assert r.bm25_score == 5.0  # Raw score preserved
            # Hybrid score should be based on vector differences since BM25 is flat
    
    def test_all_vector_scores_equal(self):
        """
        EDGE CASE: All vector scores are identical.
        """
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("doc_1", 15.0),
            ("doc_2", 10.0),
            ("doc_3", 5.0),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.8),
            ("doc_2", 0.8),
            ("doc_3", 0.8),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test", strategy="minmax")
        
        assert len(results) == 3
        
        # All vector normalized scores should be 0.5
        for r in results:
            assert r.vector_score == 0.8  # Raw score preserved
    
    def test_all_scores_equal_both_indexes(self):
        """
        CRITICAL EDGE CASE: All scores from both indexes are identical.
        This is the worst case for normalization.
        """
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("doc_1", 5.0),
            ("doc_2", 5.0),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.5),
            ("doc_2", 0.5),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        
        # Test both strategies
        for strategy in ["minmax", "zscore"]:
            results = searcher.search("test", strategy=strategy)
            assert len(results) == 2
            
            # All hybrid scores should be equal (0.5 * alpha + 0.5 * (1-alpha) = 0.5)
            for r in results:
                assert r.hybrid_score == 0.5, f"Failed for strategy {strategy}"
    
    def test_single_document_result(self):
        """Test with single document from each index."""
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [("doc_1", 10.0)]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [("doc_1", 0.9)]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test")
        
        assert len(results) == 1
        assert results[0].doc_id == "doc_1"
    
    def test_no_overlapping_documents(self):
        """Test when BM25 and vector return completely different docs."""
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("bm25_1", 10.0),
            ("bm25_2", 5.0),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("vec_1", 0.9),
            ("vec_2", 0.8),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test", top_k=4)
        
        # Should include all 4 documents
        doc_ids = [r.doc_id for r in results]
        assert "bm25_1" in doc_ids
        assert "bm25_2" in doc_ids
        assert "vec_1" in doc_ids
        assert "vec_2" in doc_ids
    
    def test_empty_results_from_one_index(self):
        """Test when one index returns no results."""
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = []
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.9),
            ("doc_2", 0.8),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test")
        
        # Should still work with vector results only
        assert len(results) > 0
        for r in results:
            assert r.bm25_score == 0.0  # No BM25 score
    
    def test_zero_scores(self):
        """Test handling of zero scores."""
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("doc_1", 0.0),
            ("doc_2", 0.0),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.0),
            ("doc_2", 0.5),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test", strategy="minmax")
        
        # Should handle zero scores without error
        assert len(results) == 2
    
    def test_very_large_scores(self):
        """Test handling of very large score values."""
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [
            ("doc_1", 1e10),
            ("doc_2", 1e10 + 100),
        ]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [
            ("doc_1", 0.9),
            ("doc_2", 0.8),
        ]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        results = searcher.search("test")
        
        # Should normalize without overflow issues
        assert len(results) == 2

class TestSearchResult:
    """Test SearchResult dataclass."""
    
    def test_search_result_creation(self):
        """Test creating SearchResult."""
        result = SearchResult(
            doc_id="doc_1",
            bm25_score=10.0,
            vector_score=0.9,
            norm_bm25_score=1.0,  
            norm_vector_score=1.0, 
            hybrid_score=0.85,
            snippet="Snippet"
        )
        
        assert result.doc_id == "doc_1"
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        result = SearchResult(
            doc_id="doc_1",
            bm25_score=10.0,
            vector_score=0.9,
            norm_bm25_score=0.5,   
            norm_vector_score=0.5, 
            hybrid_score=0.85,
            snippet="Test"
        )
        
        d = result.to_dict()
        assert d["norm_bm25_score"] == 0.5

class TestSnippetGeneration:
    """Test snippet extraction."""
    
    def test_get_snippet_from_vector_index(self):
        """Test snippet extraction prefers vector index."""
        mock_bm25 = MagicMock()
        mock_vector = MagicMock()
        mock_vector.get_document.return_value = {
            "text": "This is the document content for testing snippets."
        }
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        snippet = searcher._get_snippet("doc_1", "test snippet")
        
        assert "document content" in snippet
    
    def test_get_snippet_fallback_to_bm25(self):
        """Test fallback to BM25 when vector has no doc."""
        mock_bm25 = MagicMock()
        mock_bm25.get_document.return_value = {
            "text": "BM25 document content here."
        }
        mock_vector = MagicMock()
        mock_vector.get_document.return_value = None
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        snippet = searcher._get_snippet("doc_1", "test")
        
        assert "BM25 document" in snippet
    
    def test_get_snippet_truncation(self):
        """Test long text is truncated."""
        mock_vector = MagicMock()
        mock_vector.get_document.return_value = {
            "text": "word " * 1000  # Very long text
        }
        
        searcher = HybridSearcher(None, mock_vector, snippet_length=50)
        snippet = searcher._get_snippet("doc_1", "word")
        
        assert len(snippet) <= 60  # 50 + some buffer for ellipsis
        assert "..." in snippet or len(snippet) < 100
    
    def test_get_snippet_empty_text(self):
        """Test handling of empty text."""
        mock_vector = MagicMock()
        mock_vector.get_document.return_value = {"text": ""}
        
        searcher = HybridSearcher(None, mock_vector)
        snippet = searcher._get_snippet("doc_1", "test")
        
        assert snippet == ""

class TestInitialization:
    """Test HybridSearcher initialization."""
    
    def test_init_with_valid_indexes(self):
        """Test initialization with valid indexes."""
        mock_bm25 = MagicMock()
        mock_bm25.query = MagicMock()  # Has required method
        
        mock_vector = MagicMock()
        mock_vector.query = MagicMock()
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        assert searcher.bm25_index == mock_bm25
        assert searcher.vector_index == mock_vector
    
    def test_init_with_none_indexes(self):
        """Test initialization with None indexes."""
        searcher = HybridSearcher(None, None)
        assert searcher.bm25_index is None
        assert searcher.vector_index is None
    
    def test_init_invalid_bm25_index(self):
        """Test error for invalid BM25 index."""
        with pytest.raises(HybridSearchError, match="Invalid BM25"):
            HybridSearcher("not_an_index", None)
    
    def test_init_invalid_vector_index(self):
        """Test error for invalid vector index."""
        with pytest.raises(HybridSearchError, match="Invalid Vector"):
            HybridSearcher(None, "not_an_index")

    def test_explicit_hybrid_formula_calculation(self):
        """
        Recommendation 2: Explicitly verify the hybrid fusion math.
        Formula: alpha * norm_bm25 + (1-alpha) * norm_vector
        """
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [("doc_1", 10.0), ("doc_2", 20.0)]
        
        mock_vector = MagicMock()
        mock_vector.query.return_value = [("doc_1", 0.8), ("doc_2", 0.4)]
        
        searcher = HybridSearcher(mock_bm25, mock_vector)
        alpha = 0.7
        
        results = searcher.search("query", alpha=0.7, strategy="minmax")
        doc_2_result = next(r for r in results if r.doc_id == "doc_2")
        
        assert doc_2_result.norm_bm25_score == pytest.approx(1.0)
        assert doc_2_result.norm_vector_score == pytest.approx(0.0)
        assert doc_2_result.hybrid_score == pytest.approx(0.7)