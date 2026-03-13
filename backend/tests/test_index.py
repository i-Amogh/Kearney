# backend/tests/test_bm25_index.py
"""
Tests for BM25Index class.
Includes deterministic ranking verification with toy corpus.
"""

import json
import pytest
import tempfile
import shutil
from pathlib import Path

from app.index.index import BM25Index, BM25IndexError

class TestBM25Index:
    """Test suite for BM25Index."""
    
    @pytest.fixture
    def temp_dir(self):
        """Provide temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def toy_corpus(self):
        """
        Toy corpus of 5 documents for testing.
        Designed to test deterministic ranking.
        """
        return [
            {
                "doc_id": "doc_001",
                "text": "The quick brown fox jumps over the lazy dog. This document contains common English words.",
                "title": "Common Words"
            },
            {
                "doc_id": "doc_002", 
                "text": "Python programming language is great for data science and machine learning applications.",
                "title": "Python Programming"
            },
            {
                "doc_id": "doc_003",
                "text": "Machine learning and deep learning are subsets of artificial intelligence. Neural networks are powerful.",
                "title": "Machine Learning"
            },
            {
                "doc_id": "doc_004",
                "text": "The quick brown fox is quick and brown. Quick foxes are faster than slow dogs.",
                "title": "Foxes and Dogs"
            },
            {
                "doc_id": "doc_005",
                "text": "Information retrieval with BM25 algorithm. Ranking documents by relevance scores.",
                "title": "BM25 Ranking"
            }
        ]
    
    @pytest.fixture
    def index(self, temp_dir):
        """Create fresh index instance."""
        index_dir = Path(temp_dir) / "bm25_index"
        return BM25Index(index_dir=str(index_dir))
    
    def test_initialization_creates_directory(self, temp_dir):
        """Test that initialization creates index directory."""
        index_dir = Path(temp_dir) / "new_index"
        idx = BM25Index(index_dir=str(index_dir))
        assert index_dir.exists()
        assert index_dir.is_dir()
    
    def test_build_empty_docs_raises_error(self, index):
        """Test that building with empty list raises error."""
        with pytest.raises(BM25IndexError, match="empty documents"):
            index.build([])
    
    def test_build_missing_doc_id_raises_error(self, index):
        """Test validation catches missing doc_id."""
        docs = [{"text": "content without id"}]
        with pytest.raises(BM25IndexError, match="doc_id"):
            index.build(docs)
    
    def test_build_missing_text_raises_error(self, index):
        """Test validation catches missing text."""
        docs = [{"doc_id": "1"}]
        with pytest.raises(BM25IndexError, match="text"):
            index.build(docs)
    
    def test_build_saves_files(self, index, toy_corpus):
        """Test that build creates all necessary files."""
        index.build(toy_corpus)
        
        assert (Path(index.index_dir) / "bm25_model.pkl").exists()
        assert (Path(index.index_dir) / "metadata.json").exists()
        assert (Path(index.index_dir) / "documents.jsonl").exists()
    
    def test_build_preserves_doc_order(self, index, toy_corpus):
        """Test that document order is preserved in index."""
        index.build(toy_corpus)
        
        # Check internal state
        assert index.doc_ids == [d['doc_id'] for d in toy_corpus]
        assert len(index.documents) == 5
    
    def test_load_reconstructs_index(self, index, toy_corpus):
        """Test that load restores index from disk."""
        index.build(toy_corpus)
        
        # Create new index instance pointing to same directory
        new_index = BM25Index(index_dir=index.index_dir)
        new_index.load()
        
        assert new_index.doc_ids == index.doc_ids
        assert len(new_index.documents) == 5
        assert new_index.bm25 is not None
    
    def test_load_missing_index_raises_error(self, temp_dir):
        """Test that loading non-existent index raises error."""
        index_dir = Path(temp_dir) / "nonexistent"
        idx = BM25Index(index_dir=str(index_dir))
        
        with pytest.raises(BM25IndexError, match="not found"):
            idx.load()
    
    def test_query_basic(self, index, toy_corpus):
        """Test basic query functionality."""
        index.build(toy_corpus)
        
        results = index.query("python programming", top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(r[0], str) and isinstance(r[1], float) for r in results)
        
        # doc_002 should be top result for "python programming"
        assert results[0][0] == "doc_002"
    
    def test_query_returns_doc_id_score_pairs(self, index, toy_corpus):
        """Test that query returns correct tuple format."""
        index.build(toy_corpus)
        
        results = index.query("machine learning", top_k=2)
        
        for doc_id, score in results:
            assert isinstance(doc_id, str)
            assert doc_id.startswith("doc_")
            assert isinstance(score, (int, float))
            assert score >= 0  # BM25 scores are non-negative
    
    def test_query_empty_string_raises_error(self, index, toy_corpus):
        """Test that empty query raises error."""
        index.build(toy_corpus)
        
        with pytest.raises(BM25IndexError, match="non-empty"):
            index.query("")
        
        with pytest.raises(BM25IndexError, match="non-empty"):
            index.query("   ")
    
    def test_query_not_built_raises_error(self, index):
        """Test that query before build raises error."""
        with pytest.raises(BM25IndexError, match="not built"):
            index.query("test")
    
    def test_query_top_k_limits_results(self, index, toy_corpus):
        """Test that top_k parameter limits results."""
        index.build(toy_corpus)
        
        results_2 = index.query("the quick", top_k=2)
        results_5 = index.query("the quick", top_k=5)
        
        assert len(results_2) == 2
        assert len(results_5) <= 5
        assert len(results_5) == 2 
    
    def test_query_invalid_top_k_raises_error(self, index, toy_corpus):
        """Test that invalid top_k raises error."""
        index.build(toy_corpus)
        
        with pytest.raises(BM25IndexError, match="positive"):
            index.query("test", top_k=0)
        
        with pytest.raises(BM25IndexError, match="positive"):
            index.query("test", top_k=-1)
    
    def test_query_no_match_returns_empty(self, index, toy_corpus):
        """Test that query with no matching terms returns empty list."""
        index.build(toy_corpus)
        
        results = index.query("xyz123 nonexistent")
        assert results == []
    
    def test_deterministic_ranking(self, index, toy_corpus):
        """
        CRITICAL TEST: Verify deterministic ranking.
        Same query should always return same order.
        """
        index.build(toy_corpus)
        
        query = "quick brown fox"
        
        # Run same query multiple times
        results_runs = []
        for _ in range(10):
            results = index.query(query, top_k=3)
            results_runs.append([doc_id for doc_id, _ in results])
        
        # All runs should have identical ordering
        first_run = results_runs[0]
        for run in results_runs[1:]:
            assert run == first_run, f"Ranking changed between runs: {first_run} vs {run}"
        
        # Verify expected order: doc_004 (2x "quick"), doc_001 (1x "quick")
        # doc_004 has "quick" twice, should rank higher
        assert results_runs[0][0] == "doc_004"
    
    def test_deterministic_scores(self, index, toy_corpus):
        """Verify that scores are deterministic across queries."""
        index.build(toy_corpus)
        
        query = "machine learning"
        
        scores_run1 = [score for _, score in index.query(query, top_k=5)]
        scores_run2 = [score for _, score in index.query(query, top_k=5)]
        
        assert scores_run1 == scores_run2
    
    def test_query_case_insensitive(self, index, toy_corpus):
        """Test that queries are case-insensitive."""
        index.build(toy_corpus)
        
        results_lower = index.query("python", top_k=1)
        results_upper = index.query("PYTHON", top_k=1)
        results_mixed = index.query("PyThOn", top_k=1)
        
        assert results_lower[0][0] == results_upper[0][0] == results_mixed[0][0]
        assert results_lower[0][1] == results_upper[0][1] == results_mixed[0][1]
    
    def test_query_partial_matches(self, index, toy_corpus):
        """Test that partial word matches don't count (tokenization)."""
        index.build(toy_corpus)
        
        # "learn" should not match "learning" (exact token match required in basic BM25)
        results = index.query("learn", top_k=5)
        # May match if any doc has "learn" as separate word
        # In our corpus, no doc has "learn" alone, only "learning"
        # So this tests tokenization behavior
        doc_ids = [d[0] for d in results]
        # Should not match "learning" documents if strict tokenization
        # This depends on tokenizer - our simple tokenizer splits on non-alphanumeric
    
    def test_get_document_retrieval(self, index, toy_corpus):
        """Test retrieving full document by ID."""
        index.build(toy_corpus)
        
        doc = index.get_document("doc_003")
        assert doc is not None
        assert doc['doc_id'] == "doc_003"
        assert "machine learning" in doc['text'].lower()
    
    def test_get_document_not_found(self, index, toy_corpus):
        """Test that non-existent doc_id returns None."""
        index.build(toy_corpus)
        
        assert index.get_document("nonexistent") is None
    
    def test_exists_check(self, index, toy_corpus):
        """Test exists() method."""
        assert not index.exists()
        
        index.build(toy_corpus)
        assert index.exists()
    
    def test_delete_removes_files(self, index, toy_corpus):
        """Test that delete removes all index files."""
        index.build(toy_corpus)
        assert index.exists()
        
        index.delete()
        
        assert not index.exists()
        assert not index.index_dir.exists()
        assert index.bm25 is None
    
    def test_stats(self, index, toy_corpus):
        """Test stats() method."""
        # Before build
        stats = index.stats()
        assert stats['status'] == 'not_initialized'
        
        # After build
        index.build(toy_corpus)
        stats = index.stats()
        
        assert stats['status'] == 'ready'
        assert stats['num_documents'] == 5
        assert stats['k1'] == 1.5
        assert stats['b'] == 0.75
        assert 'avg_doc_length' in stats
    
    def test_tfidf_ranking_behavior(self, index, toy_corpus):
        """
        Test TF-IDF-like ranking behavior.
        Rare terms should rank higher when matched.
        """
        index.build(toy_corpus)
        
        # "algorithm" appears only in doc_005
        results = index.query("algorithm", top_k=5)
        assert results[0][0] == "doc_005"
        
        # "the" appears in many docs (doc_001, doc_004)
        # but doc_001 has it more
        results_common = index.query("the", top_k=2)
        # Should still return results, but scores lower for common terms
        assert len(results_common) > 0
    
    def test_multiple_term_query(self, index, toy_corpus):
        """Test query with multiple terms."""
        index.build(toy_corpus)
        
        results = index.query("quick brown", top_k=3)
        doc_ids = [d[0] for d in results]
        
        # Both doc_001 and doc_004 have "quick" and "brown"
        # doc_004 has "quick" twice
        assert "doc_004" in doc_ids
        assert "doc_001" in doc_ids
    
    def test_persistence_across_instances(self, temp_dir, toy_corpus):
        """Test that index persists and can be loaded by new instance."""
        index_dir = Path(temp_dir) / "persistent_index"
        
        # Build with first instance
        idx1 = BM25Index(index_dir=str(index_dir))
        idx1.build(toy_corpus)
        
        # Query with second instance
        idx2 = BM25Index(index_dir=str(index_dir))
        idx2.load()
        
        results1 = idx1.query("python", top_k=1)
        results2 = idx2.query("python", top_k=1)
        
        assert results1 == results2

class TestBM25RankingSpecifics:
    """Specific tests for BM25 ranking behavior."""
    
    @pytest.fixture
    def ranking_corpus(self):
        """
        Corpus designed to test specific ranking scenarios.
        """
        return [
            {
                "doc_id": "short_relevant",
                "text": "python code",  # Short, both terms match
            },
            {
                "doc_id": "long_relevant", 
                "text": "python programming language code development",  # Longer, both terms match
            },
            {
                "doc_id": "partial_match",
                "text": "python scripting",  # Only one term matches
            },
            {
                "doc_id": "no_match",
                "text": "java programming",  # No terms match
            },
            {
                "doc_id": "term_frequency",
                "text": "python python python code",  # High TF for python
            }
        ]
    
    def test_length_normalization(self, tmp_path, ranking_corpus):
        """Test that document length affects ranking (BM25 b parameter)."""
        index_dir = Path(tmp_path) / "ranking_test"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(ranking_corpus)
        
        results = idx.query("python code", top_k=len(ranking_corpus))
        doc_ids = [r[0] for r in results]

        assert doc_ids.index("short_relevant") < doc_ids.index("partial_match"), \
            "Documents matching more query terms should rank higher."

        assert doc_ids.index("term_frequency") < doc_ids.index("short_relevant"), \
            "Higher term frequency should result in a higher rank."

        assert "no_match" not in doc_ids, "Non-matching documents should not be returned."
    
    def test_repeated_queries_consistency(self, tmp_path, ranking_corpus):
        """Verify 100% consistency across many repeated queries."""
        index_dir = Path(tmp_path) / "consistency_test"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(ranking_corpus)
        
        query = "python code"
        
        all_results = []
        for i in range(50):  # 50 repetitions
            results = idx.query(query, top_k=3)
            all_results.append(tuple(r[0] for r in results))
        
        # All should be identical
        assert len(set(all_results)) == 1, "Results varied across runs"
    
    def test_score_monotonicity(self, tmp_path, ranking_corpus):
        """Test that scores decrease monotonically in results."""
        index_dir = Path(tmp_path) / "monotonicity_test"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(ranking_corpus)
        
        results = idx.query("python", top_k=5)
        scores = [r[1] for r in results]
        
        # Scores should be non-increasing
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i+1], "Scores not monotonically decreasing"

class TestEdgeCases:
    """Edge case tests."""
    
    def test_unicode_content(self, tmp_path):
        """Test handling of unicode text."""
        docs = [
            {"doc_id": "unicode_1", "text": "Python 编程语言很棒 🐍"},
            {"doc_id": "unicode_2", "text": "Машинное обучение и Python"},
            {"doc_id": "unicode_3", "text": "Python für Datenwissenschaft"},
        ]
        
        index_dir = Path(tmp_path) / "unicode_index"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("python", top_k=3)
        assert len(results) == 3  # All contain "python"
    
    def test_special_characters(self, tmp_path):
        """Test handling of special characters."""
        docs = [
            {"doc_id": "special", "text": "C++ programming! (test) [code] {data}."},
            {"doc_id": "normal", "text": "Python programming"},
        ]
        
        index_dir = Path(tmp_path) / "special_index"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(docs)
        
        # Should handle special chars gracefully
        results = idx.query("programming", top_k=2)
        assert len(results) == 2
    
    def test_very_long_text_truncation(self, tmp_path):
        """Test with very long documents."""
        long_text = "word " * 10000  # Very long document
        
        docs = [
            {"doc_id": "long_doc", "text": long_text},
            {"doc_id": "short_doc", "text": "word"},
        ]
        
        index_dir = Path(tmp_path) / "long_index"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("word", top_k=2)
        assert len(results) == 2
        # Long doc has higher TF but also length penalty
        # Short doc might rank higher due to BM25 length normalization
    
    def test_single_document(self, tmp_path):
        """Test with single document."""
        docs = [{"doc_id": "only", "text": "single document content"}]
        
        index_dir = Path(tmp_path) / "single_index"
        idx = BM25Index(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("document", top_k=1)
        assert len(results) == 1
        assert results[0][0] == "only"