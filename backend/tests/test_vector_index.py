# backend/tests/test_vector_index.py
"""
Tests for VectorIndex class using sentence-transformers and FAISS.
Includes cosine similarity verification.
"""

import os
import json
import pytest
import tempfile
import numpy as np
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

faiss = pytest.importorskip("faiss")
st = pytest.importorskip("sentence_transformers")

from app.index.vector_index import VectorIndex, VectorIndexError

class TestVectorIndex:
    """Test suite for VectorIndex."""
    
    @pytest.fixture
    def temp_dir(self):
        """Provide temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def sample_docs(self):
        """
        5 sample documents for testing.
        Designed to test semantic similarity.
        """
        return [
            {
                "doc_id": "doc_001",
                "text": "Machine learning is a subset of artificial intelligence.",
                "title": "ML Intro"
            },
            {
                "doc_id": "doc_002",
                "text": "Deep learning uses neural networks with many layers.",
                "title": "Deep Learning"
            },
            {
                "doc_id": "doc_003",
                "text": "Python is a popular programming language for data science.",
                "title": "Python Programming"
            },
            {
                "doc_id": "doc_004",
                "text": "Artificial intelligence and machine learning are transforming technology.",
                "title": "AI Transformation"
            },
            {
                "doc_id": "doc_005",
                "text": "The quick brown fox jumps over the lazy dog.",
                "title": "Pangram"
            }
        ]
    
    @pytest.fixture
    def index(self, temp_dir):
        """Create fresh index instance."""
        index_dir = Path(temp_dir) / "vector_index"
        return VectorIndex(
            index_dir=str(index_dir),
            model_name="all-MiniLM-L6-v2",
            dimension=384
        )
    
    def test_initialization(self, temp_dir):
        """Test index initialization."""
        index_dir = Path(temp_dir) / "test_index"
        idx = VectorIndex(
            index_dir=str(index_dir),
            model_name="all-MiniLM-L6-v2",
            dimension=384
        )
        
        assert idx.model_name == "all-MiniLM-L6-v2"
        assert idx.dimension == 384
        assert idx.index is None
        assert index_dir.exists()
    
    def test_initialization_missing_dependencies(self, temp_dir, monkeypatch):
        """Test error when dependencies missing."""
        # Mock dependencies as unavailable
        import app.index.vector_index as vi
        monkeypatch.setattr(vi, 'SENTENCE_TRANSFORMERS_AVAILABLE', False)
        
        with pytest.raises(VectorIndexError, match="sentence-transformers"):
            VectorIndex()
    
    def test_build_empty_docs_raises_error(self, index):
        """Test building with empty docs raises error."""
        with pytest.raises(VectorIndexError, match="empty"):
            index.build([])
    
    def test_build_missing_doc_id(self, index):
        """Test validation catches missing doc_id."""
        docs = [{"text": "content"}]
        with pytest.raises(VectorIndexError, match="doc_id"):
            index.build(docs)
    
    def test_build_missing_text(self, index):
        """Test validation catches missing text."""
        docs = [{"doc_id": "1"}]
        with pytest.raises(VectorIndexError, match="text"):
            index.build(docs)
    
    def test_build_invalid_text(self, index):
        """Test validation catches invalid text."""
        docs = [{"doc_id": "1", "text": ""}]
        with pytest.raises(VectorIndexError, match="invalid"):
            index.build(docs)
    
    def test_build_creates_files(self, index, sample_docs):
        """Test that build creates all necessary files."""
        index.build(sample_docs)
        
        assert (Path(index.index_dir) / "faiss_index.bin").exists()
        assert (Path(index.index_dir) / "metadata.json").exists()
        assert (Path(index.index_dir) / "doc_mapping.pkl").exists()
    
    def test_build_computes_corpus_hash(self, index, sample_docs):
        """Test that corpus hash is computed."""
        index.build(sample_docs)
        
        assert index.corpus_hash is not None
        assert len(index.corpus_hash) == 16  # First 16 chars of SHA-256
        
        # Same docs should produce same hash
        index2 = VectorIndex(index_dir=str(index.index_dir) + "_2")
        index2.build(sample_docs)
        assert index2.corpus_hash == index.corpus_hash
    
    def test_metadata_content(self, index, sample_docs):
        """Test metadata file contents."""
        index.build(sample_docs)
        
        meta_path = Path(index.index_dir) / "metadata.json"
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        assert metadata['model_name'] == "all-MiniLM-L6-v2"
        assert metadata['dimension'] == 384
        assert metadata['corpus_hash'] == index.corpus_hash
        assert metadata['num_documents'] == 5
        assert metadata['similarity'] == "cosine"
        assert metadata['index_type'] == "IndexFlatIP"
    
    def test_load_reconstructs_index(self, index, sample_docs):
        """Test that load restores index from disk."""
        index.build(sample_docs)
        
        # Create new instance
        new_index = VectorIndex(index_dir=index.index_dir)
        new_index.load()
        
        assert new_index.index is not None
        assert new_index.doc_ids == index.doc_ids
        assert len(new_index.documents) == 5
        assert new_index.corpus_hash == index.corpus_hash
    
    def test_load_missing_files_raises_error(self, temp_dir):
        """Test loading non-existent index raises error."""
        index_dir = Path(temp_dir) / "empty"
        index_dir.mkdir()
        idx = VectorIndex(index_dir=str(index_dir))
        
        with pytest.raises(VectorIndexError, match="not found"):
            idx.load()
    
    def test_load_model_mismatch_raises_error(self, index, sample_docs):
        """Test that model mismatch raises error."""
        index.build(sample_docs)
        
        # Modify metadata to simulate different model
        meta_path = Path(index.index_dir) / "metadata.json"
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        metadata['model_name'] = "different-model"
        
        with open(meta_path, 'w') as f:
            json.dump(metadata, f)
        
        # Try to load with original model name
        with pytest.raises(VectorIndexError, match="Model mismatch"):
            index.load()
    
    def test_query_basic(self, index, sample_docs):
        """Test basic query functionality."""
        index.build(sample_docs)
        
        results = index.query("machine learning", top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(r[0], str) and isinstance(r[1], float) for r in results)
        
        # Scores should be between -1 and 1 (cosine similarity)
        for doc_id, score in results:
            assert -1.0 <= score <= 1.0, f"Score {score} out of cosine range"
    
    def test_query_semantic_similarity(self, index, sample_docs):
        """
        Test that semantic similarity works.
        Query about ML should return ML-related docs first.
        """
        index.build(sample_docs)
        
        results = index.query("artificial intelligence and ML", top_k=3)
        doc_ids = [r[0] for r in results]
        
        # doc_001 (ML) and doc_004 (AI/ML) should be in top results
        assert "doc_001" in doc_ids or "doc_004" in doc_ids
        
        # doc_005 (pangram) should not be in top 3
        assert "doc_005" not in doc_ids
    
    def test_query_returns_sorted_results(self, index, sample_docs):
        """Test that results are sorted by score descending."""
        index.build(sample_docs)
        
        results = index.query("python programming", top_k=5)
        scores = [r[1] for r in results]
        
        # Check descending order
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i+1], "Results not sorted by score"
    
    def test_query_top_k_limits_results(self, index, sample_docs):
        """Test that top_k parameter works."""
        index.build(sample_docs)
        
        results_2 = index.query("machine learning", top_k=2)
        results_5 = index.query("machine learning", top_k=5)
        
        assert len(results_2) == 2
        assert len(results_5) == 5
    
    def test_query_empty_string_raises_error(self, index, sample_docs):
        """Test that empty query raises error."""
        index.build(sample_docs)
        
        with pytest.raises(VectorIndexError, match="non-empty"):
            index.query("")
        
        with pytest.raises(VectorIndexError, match="non-empty"):
            index.query("   ")
    
    def test_query_not_built_raises_error(self, index):
        """Test query before build raises error."""
        with pytest.raises(VectorIndexError, match="not built"):
            index.query("test")
    
    def test_query_invalid_top_k(self, index, sample_docs):
        """Test invalid top_k raises error."""
        index.build(sample_docs)
        
        with pytest.raises(VectorIndexError, match="positive"):
            index.query("test", top_k=0)
        
        with pytest.raises(VectorIndexError, match="positive"):
            index.query("test", top_k=-1)
    
    def test_cosine_similarity_range(self, index, sample_docs):
        """
        CRITICAL TEST: Verify cosine similarity is in [-1, 1].
        """
        index.build(sample_docs)
        
        # Query multiple times with different queries
        queries = [
            "machine learning",
            "python programming",
            "artificial intelligence",
            "the quick brown fox"
        ]
        
        for query in queries:
            results = index.query(query, top_k=5)
            for doc_id, score in results:
                assert -1.0 <= score <= 1.0, \
                    f"Cosine similarity {score} out of range for {doc_id}"
                # For normalized vectors with IP, scores should be >= 0
                assert score >= 0, f"Score {score} negative (vectors not normalized?)"
    
    def test_cosine_similarity_monotonicity(self, index, sample_docs):
        """Test that more similar docs have higher scores."""
        index.build(sample_docs)
        
        # Query about ML
        results = index.query("machine learning", top_k=5)
        
        # doc_001 is about ML, should have higher score than doc_005 (pangram)
        scores_dict = {r[0]: r[1] for r in results}
        
        if "doc_001" in scores_dict and "doc_005" in scores_dict:
            assert scores_dict["doc_001"] > scores_dict["doc_005"], \
                "ML doc should score higher than unrelated pangram"
    
    def test_verify_cosine_similarity_manual(self, index, sample_docs):
        """Test manual cosine similarity verification method."""
        index.build(sample_docs)
        
        # Compare doc_001 and doc_002 (both ML-related)
        similarity = index.verify_cosine_similarity("doc_001", "doc_002")
        
        assert isinstance(similarity, float)
        assert -1.0 <= similarity <= 1.0
        
        # Should be relatively high (both about ML/AI)
        assert similarity > 0.3, f"ML docs should be similar, got {similarity}"
        
        # Compare doc_001 (ML) and doc_005 (pangram) - should be low
        similarity_unrelated = index.verify_cosine_similarity("doc_001", "doc_005")
        assert similarity_unrelated < similarity, \
            f"Related docs ({similarity}) should score higher than unrelated docs ({similarity_unrelated})"
    
    def test_get_document(self, index, sample_docs):
        """Test document retrieval by ID."""
        index.build(sample_docs)
        
        doc = index.get_document("doc_003")
        assert doc is not None
        assert doc['doc_id'] == "doc_003"
        assert "Python" in doc['text']
    
    def test_get_document_not_found(self, index, sample_docs):
        """Test non-existent doc returns None."""
        index.build(sample_docs)
        assert index.get_document("nonexistent") is None
    
    def test_exists(self, index, sample_docs):
        """Test exists() method."""
        assert not index.exists()
        index.build(sample_docs)
        assert index.exists()
    
    def test_delete(self, index, sample_docs):
        """Test delete removes all files."""
        index.build(sample_docs)
        assert index.exists()
        
        index.delete()
        
        assert not index.exists()
        assert index.index is None
    
    def test_stats(self, index, sample_docs):
        """Test stats() method."""
        # Before build
        stats = index.stats()
        assert stats['status'] == 'not_initialized'
        
        # After build
        index.build(sample_docs)
        stats = index.stats()
        
        assert stats['status'] == 'ready'
        assert stats['model_name'] == "all-MiniLM-L6-v2"
        assert stats['dimension'] == 384
        assert stats['num_documents'] == 5
        assert stats['similarity'] == 'cosine'
    
    def test_deterministic_encoding(self, index, sample_docs):
        """Test that same text produces same embedding."""
        index.build(sample_docs)
        
        # Encode same text twice
        vec1 = index._encode_texts(["machine learning"])
        vec2 = index._encode_texts(["machine learning"])
        
        assert np.allclose(vec1, vec2, atol=1e-6), "Encodings not deterministic"
    
    def test_persistence_across_instances(self, temp_dir, sample_docs):
        """Test that index persists correctly."""
        index_dir = Path(temp_dir) / "persistent_vector"
        
        # Build with first instance
        idx1 = VectorIndex(index_dir=str(index_dir))
        idx1.build(sample_docs)
        
        # Query with second instance
        idx2 = VectorIndex(index_dir=str(index_dir))
        idx2.load()
        
        results1 = idx1.query("machine learning", top_k=3)
        results2 = idx2.query("machine learning", top_k=3)
        
        # Should get identical results
        assert [r[0] for r in results1] == [r[0] for r in results2]
        assert [r[1] for r in results1] == pytest.approx([r[1] for r in results2], abs=1e-5)


class TestCosineSimilaritySpecifics:
    """Specific tests for cosine similarity correctness."""
    
    @pytest.fixture
    def similarity_docs(self):
        """Documents designed to test cosine similarity properties."""
        return [
            {
                "doc_id": "identical_1",
                "text": "This is exactly the same text.",
            },
            {
                "doc_id": "identical_2",
                "text": "This is exactly the same text.",
            },
            {
                "doc_id": "similar",
                "text": "This is almost the same text.",
            },
            {
                "doc_id": "different",
                "text": "Completely different content here.",
            },
            {
                "doc_id": "opposite",
                "text": "Nothing alike whatsoever in this document.",
            }
        ]
    
    def test_identical_texts_have_similarity_one(self, tmp_path, similarity_docs):
        """Test that identical texts have cosine similarity ~1.0."""
        index_dir = Path(tmp_path) / "sim_test"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(similarity_docs)
        
        # Query with exact text from doc_1
        results = idx.query("This is exactly the same text.", top_k=2)
        
        # First result should be itself with score ~1.0
        assert results[0][0] in ["identical_1", "identical_2"]
        assert results[0][1] > 0.99, f"Self-similarity should be ~1.0, got {results[0][1]}"
        
        # Second should be the other identical doc
        assert results[1][0] in ["identical_1", "identical_2"]
        assert results[1][1] > 0.99, "Identical docs should have similarity ~1.0"
    
    def test_similar_texts_high_score(self, tmp_path, similarity_docs):
        """Test that similar texts have high but not perfect score."""
        index_dir = Path(tmp_path) / "sim_test2"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(similarity_docs)
        
        similarity = idx.verify_cosine_similarity("identical_1", "similar")
        
        # Should be high but less than 1.0
        assert 0.8 < similarity < 0.99, f"Similar docs should have 0.8 < sim < 0.99, got {similarity}"
    
    def test_different_texts_lower_score(self, tmp_path, similarity_docs):
        """Test that different texts have lower scores."""
        index_dir = Path(tmp_path) / "sim_test3"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(similarity_docs)
        
        sim_identical = idx.verify_cosine_similarity("identical_1", "identical_2")
        sim_different = idx.verify_cosine_similarity("identical_1", "different")
        
        assert sim_different < sim_identical, \
            f"Different docs ({sim_different}) should score less than identical ({sim_identical})"

class TestEdgeCases:
    """Edge case tests."""
    
    def test_unicode_content(self, tmp_path):
        """Test handling of unicode text."""
        docs = [
            {"doc_id": "unicode_1", "text": "Python 编程语言很棒"},
            {"doc_id": "unicode_2", "text": "Машинное обучение"},
            {"doc_id": "unicode_3", "text": "Python für alle"},
        ]
        
        index_dir = Path(tmp_path) / "unicode_vector"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("Python programming", top_k=3)
        assert len(results) == 3
    
    def test_very_long_text(self, tmp_path):
        """Test with long documents."""
        long_text = "word " * 1000
        
        docs = [
            {"doc_id": "long", "text": long_text},
            {"doc_id": "short", "text": "word"},
        ]
        
        index_dir = Path(tmp_path) / "long_vector"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("word", top_k=2)
        assert len(results) == 2
    
    def test_single_document(self, tmp_path):
        """Test with single document."""
        docs = [{"doc_id": "only", "text": "single document"}]
        
        index_dir = Path(tmp_path) / "single_vector"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("document", top_k=1)
        assert len(results) == 1
        assert results[0][0] == "only"
        assert results[0][1] > 0.5
    
    def test_special_characters(self, tmp_path):
        """Test with special characters."""
        docs = [
            {"doc_id": "special", "text": "C++ programming! (test) [code] {data}."},
            {"doc_id": "normal", "text": "Python programming"},
        ]
        
        index_dir = Path(tmp_path) / "special_vector"
        idx = VectorIndex(index_dir=str(index_dir))
        idx.build(docs)
        
        results = idx.query("programming", top_k=2)
        assert len(results) == 2