# backend/app/search/hybrid.py
"""
Hybrid search implementation combining BM25 and vector similarity scores.
Supports multiple normalization strategies for score fusion.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Literal
from enum import Enum

# Import index classes with graceful fallback
try:
    from app.index.index import BM25Index
    from app.index.vector_index import VectorIndex
    INDEXES_AVAILABLE = True
except ImportError:
    INDEXES_AVAILABLE = False
    BM25Index = None
    VectorIndex = None

class HybridSearchError(Exception):
    """Custom exception for hybrid search operations."""
    pass

class NormalizationStrategy(Enum):
    """Supported normalization strategies."""
    MINMAX = "minmax"
    ZSCORE = "zscore"

@dataclass
class SearchResult:
    """
    Result from hybrid search.
    
    Attributes:
        doc_id: Document identifier
        bm25_score: Raw BM25 score
        vector_score: Raw vector (cosine) score
        hybrid_score: Fused normalized score
        snippet: Text snippet from document
    """
    doc_id: str
    bm25_score: float
    vector_score: float
    norm_bm25_score: float   
    norm_vector_score: float 
    hybrid_score: float
    snippet: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "doc_id": self.doc_id,
            "bm25_score": self.bm25_score,
            "vector_score": self.vector_score,
            "norm_bm25_score": self.norm_bm25_score,
            "norm_vector_score": self.norm_vector_score,
            "hybrid_score": self.hybrid_score,
            "snippet": self.snippet
        }

class HybridSearcher:
    """
    Hybrid search combining sparse (BM25) and dense (vector) retrieval.
    
    Score fusion formula: hybrid = alpha * norm_bm25 + (1-alpha) * norm_vector
    
    Supports min-max and z-score normalization strategies.
    """
    
    EPSILON = 1e-10  # Prevent division by zero
    
    def __init__(
        self,
        bm25_index: Optional[BM25Index] = None,
        vector_index: Optional[VectorIndex] = None,
        snippet_length: int = 200
    ):
        """
        Initialize hybrid searcher.
        
        Args:
            bm25_index: BM25 index instance
            vector_index: Vector index instance
            snippet_length: Maximum length of text snippets
            
        Raises:
            HybridSearchError: If indexes not provided and not available
        """
        if not INDEXES_AVAILABLE and (bm25_index is None or vector_index is None):
            raise HybridSearchError("Index classes not available and no indexes provided")
        
        self.bm25_index = bm25_index
        self.vector_index = vector_index
        self.snippet_length = snippet_length
        
        # Validate indexes
        if self.bm25_index is not None and not hasattr(self.bm25_index, 'query'):
            raise HybridSearchError("Invalid BM25 index provided")
        if self.vector_index is not None and not hasattr(self.vector_index, 'query'):
            raise HybridSearchError("Invalid Vector index provided")
    
    def _normalize_minmax(self, scores: np.ndarray) -> np.ndarray:
        """
        Apply min-max normalization to scores.
        
        Formula: (x - min) / (max - min + epsilon)
        
        Args:
            scores: Array of raw scores
            
        Returns:
            Normalized scores in [0, 1]
        """
        if len(scores) == 0:
            return scores
        
        min_val = np.min(scores)
        max_val = np.max(scores)
        range_val = max_val - min_val
        
        # Handle edge case: all scores equal
        if range_val < self.EPSILON:
            return np.ones_like(scores) * 0.5  # Return mid-point
        
        # normalized = (scores - min_val) / (range_val + self.EPSILON)
        normalized = (scores - min_val) / (range_val)
        return np.clip(normalized, 0.0, 1.0)
    
    def _normalize_zscore(self, scores: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization with sigmoid squashing.
        
        Formula: z = (x - mean) / (std + epsilon), then sigmoid(z)
        
        Args:
            scores: Array of raw scores
            
        Returns:
            Normalized scores in (0, 1)
        """
        if len(scores) == 0:
            return scores
        
        mean_val = np.mean(scores)
        std_val = np.std(scores)
        
        # Handle edge case: all scores equal (std ~ 0)
        if std_val < self.EPSILON:
            return np.ones_like(scores) * 0.5  # Return mid-point
        
        z_scores = (scores - mean_val) / (std_val + self.EPSILON)
        
        # Apply sigmoid to squash to (0, 1)
        normalized = 1 / (1 + np.exp(-z_scores))
        return normalized
    
    def _normalize_scores(
        self, 
        scores: np.ndarray, 
        strategy: Literal["minmax", "zscore"]
    ) -> np.ndarray:
        """
        Normalize scores using specified strategy.
        
        Args:
            scores: Raw scores array
            strategy: Normalization strategy ('minmax' or 'zscore')
            
        Returns:
            Normalized scores
        """
        if strategy == NormalizationStrategy.MINMAX.value:
            return self._normalize_minmax(scores)
        elif strategy == NormalizationStrategy.ZSCORE.value:
            return self._normalize_zscore(scores)
        else:
            raise HybridSearchError(f"Unknown normalization strategy: {strategy}")
    
    def _get_snippet(self, doc_id: str, query: str) -> str:
        """
        Extract relevant snippet from document.
        
        Args:
            doc_id: Document ID
            query: Search query (for highlighting context)
            
        Returns:
            Text snippet
        """
        # Try to get from vector index first (has full documents)
        doc = None
        if self.vector_index is not None:
            doc = self.vector_index.get_document(doc_id)
        
        if doc is None and self.bm25_index is not None:
            doc = self.bm25_index.get_document(doc_id)
        
        if doc is None:
            return ""
        
        text = doc.get('text', '')
        if not text:
            return ""
        
        # Truncate to snippet length
        if len(text) <= self.snippet_length:
            return text
        
        # Try to find query terms for better snippet
        query_terms = query.lower().split()
        text_lower = text.lower()
        
        # Find best position containing query terms
        best_pos = 0
        best_score = -1
        
        for i in range(0, len(text) - self.snippet_length, 50):
            window = text_lower[i:i + self.snippet_length]
            score = sum(1 for term in query_terms if term in window)
            if score > best_score:
                best_score = score
                best_pos = i
        
        snippet = text[best_pos:best_pos + self.snippet_length]
        
        # Add ellipsis if truncated
        if best_pos > 0:
            snippet = "..." + snippet
        if best_pos + self.snippet_length < len(text):
            snippet = snippet + "..."
        
        return snippet
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        strategy: Literal["minmax", "zscore"] = "minmax"
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining BM25 and vector scores.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            alpha: Weight for BM25 (0-1), vector gets (1-alpha)
            strategy: Score normalization strategy ('minmax' or 'zscore')
            
        Returns:
            List of SearchResult objects sorted by hybrid score
            
        Raises:
            HybridSearchError: If indexes not available or invalid parameters
        """
        # Validate parameters
        if not query or not isinstance(query, str) or not query.strip():
            raise HybridSearchError("Query must be a non-empty string")
        
        if not 0 <= alpha <= 1:
            raise HybridSearchError(f"Alpha must be in [0, 1], got {alpha}")
        
        if top_k <= 0:
            raise HybridSearchError(f"top_k must be positive, got {top_k}")
        
        # Check indexes
        if self.bm25_index is None and self.vector_index is None:
            raise HybridSearchError("No search indexes available")
        
        # Retrieve results from both indexes
        bm25_results: Dict[str, float] = {}
        vector_results: Dict[str, float] = {}
        
        # Get BM25 results
        if self.bm25_index is not None:
            try:
                bm25_raw = self.bm25_index.query(query, top_k=top_k * 2)  # Get more for fusion
                bm25_results = {doc_id: float(score) for doc_id, score in bm25_raw}
            except Exception as e:
                # Log warning but continue with vector only
                print(f"Warning: BM25 query failed: {e}")
        
        # Get vector results
        if self.vector_index is not None:
            try:
                vector_raw = self.vector_index.query(query, top_k=top_k * 2)
                vector_results = {doc_id: float(score) for doc_id, score in vector_raw}
            except Exception as e:
                print(f"Warning: Vector query failed: {e}")
        
        # Combine document IDs
        all_doc_ids = set(bm25_results.keys()) | set(vector_results.keys())
        
        if not all_doc_ids:
            return []
        
        # Build score arrays
        doc_id_list = sorted(all_doc_ids)  # Deterministic ordering
        bm25_scores = np.array([bm25_results.get(doc_id, 0.0) for doc_id in doc_id_list])
        vector_scores = np.array([vector_results.get(doc_id, 0.0) for doc_id in doc_id_list])
        
        # Normalize scores
        bm25_norm = self._normalize_scores(bm25_scores, strategy)
        vector_norm = self._normalize_scores(vector_scores, strategy)
        
        # Fuse scores
        hybrid_scores = alpha * bm25_norm + (1 - alpha) * vector_norm
        
        # Get top-k indices
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            doc_id = doc_id_list[idx]
            snippet = self._get_snippet(doc_id, query)
            
            result = SearchResult(
                doc_id=doc_id_list[idx],
                bm25_score=float(bm25_scores[idx]),
                vector_score=float(vector_scores[idx]),
                norm_bm25_score=float(bm25_norm[idx]),    
                norm_vector_score=float(vector_norm[idx]), 
                hybrid_score=float(hybrid_scores[idx]),
                # snippet=snippet
                snippet=self._get_snippet(doc_id_list[idx], query)
            )
            results.append(result)
        
        return results
    
    def search_bm25_only(
        self,
        query: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Search using BM25 only (alpha=1.0).
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Search results
        """
        return self.search(query, top_k=top_k, alpha=1.0, strategy="minmax")
    
    def search_vector_only(
        self,
        query: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Search using vector only (alpha=0.0).
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Search results
        """
        return self.search(query, top_k=top_k, alpha=0.0, strategy="minmax")