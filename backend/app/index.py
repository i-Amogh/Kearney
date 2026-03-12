# backend/app/index/bm25_index.py
"""
BM25 Index implementation for document retrieval.
Uses rank-bm25 library for efficient sparse retrieval.
"""

import os
import json
import pickle
import argparse
import shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

# Import rank-bm25 with fallback handling
try:
    from rank_bm25 import BM25Okapi
    RANK_BM25_AVAILABLE = True
except ImportError:
    RANK_BM25_AVAILABLE = False
    BM25Okapi = None

class BM25IndexError(Exception):
    """Custom exception for BM25 index operations."""
    pass

class BM25Index:
    """
    BM25 index for document retrieval.
    
    Handles:
    - Tokenization and indexing of documents
    - Persistent storage to disk
    - Top-k retrieval with deterministic ranking
    """
    
    DEFAULT_INDEX_DIR = "data/index/bm25"
    
    def __init__(
        self, 
        index_dir: str = DEFAULT_INDEX_DIR,
        k1: float = 1.5,
        b: float = 0.75
    ):
        """
        Initialize BM25 index.
        
        Args:
            index_dir: Directory to store index files
            k1: BM25 parameter (term frequency saturation)
            b: BM25 parameter (length normalization)
        """
        if not RANK_BM25_AVAILABLE:
            raise BM25IndexError(
                "rank-bm25 library not installed. "
                "Install with: pip install rank-bm25"
            )
        
        self.index_dir = Path(index_dir)
        self.k1 = k1
        self.b = b
        
        # Internal state
        self.bm25: Optional[BM25Okapi] = None
        self.doc_ids: List[str] = []
        self.documents: List[Dict] = []
        self.tokenized_corpus: List[List[str]] = []
        
        # Ensure index directory exists
        self.index_dir.mkdir(parents=True, exist_ok=True)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple whitespace tokenization (case-insensitive).
        
        For production, consider using a proper tokenizer like:
        - nltk.word_tokenize
        - spacy
        - transformers tokenizer
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of lowercase tokens
        """
        # Simple but deterministic tokenization
        # Split on whitespace and punctuation, lowercase
        text = text.lower()
        # Keep alphanumeric characters and spaces
        text = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in text)
        tokens = [t for t in text.split() if t]
        return tokens
    
    def _get_index_path(self, filename: str) -> Path:
        """Get full path for an index file."""
        return self.index_dir / filename

    def build(self, docs: List[Dict]) -> None:
        """Builds the index with strict input validation."""
        if not docs:
            raise BM25IndexError("Cannot build index with empty documents list")
        
        for i, doc in enumerate(docs):
            if 'doc_id' not in doc:
                raise BM25IndexError(f"Document {i} missing required field: doc_id")
            if 'text' not in doc:
                raise BM25IndexError(f"Document {i} missing required field: text")

        self.documents = docs.copy()
        self.doc_ids = [doc.get('doc_id') for doc in docs]
        
        tokenized_corpus = []
        for doc in docs:
            title = str(doc.get('title', '')).strip()
            text = str(doc.get('text', '')).strip()
            combined = f"{title} {text}".strip()
            tokenized_corpus.append(self._tokenize(combined))
        
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        self._save_index()
    
    def _save_index(self) -> None:
        """Persist index to disk."""
        if self.bm25 is None:
            raise BM25IndexError("No index to save. Call build() first.")
        
        # Save BM25 object (contains term frequencies, etc.)
        bm25_path = self._get_index_path("bm25_model.pkl")
        with open(bm25_path, 'wb') as f:
            pickle.dump(self.bm25, f)
        
        # Save document metadata
        meta_path = self._get_index_path("metadata.json")
        metadata = {
            'doc_ids': self.doc_ids,
            'k1': self.k1,
            'b': self.b,
            'num_docs': len(self.documents),
            'version': '1.0'
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        
        # Save full documents (for retrieval)
        docs_path = self._get_index_path("documents.jsonl")
        with open(docs_path, 'w', encoding='utf-8') as f:
            for doc in self.documents:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    
    def load(self) -> None:
        """
        Load index from disk.
        
        Raises:
            BM25IndexError: If index files not found or corrupted
        """
        bm25_path = self._get_index_path("bm25_model.pkl")
        meta_path = self._get_index_path("metadata.json")
        docs_path = self._get_index_path("documents.jsonl")
        
        # Check files exist
        for path in [bm25_path, meta_path, docs_path]:
            if not path.exists():
                raise BM25IndexError(f"Index file not found: {path}")
        
        # Load BM25 model
        with open(bm25_path, 'rb') as f:
            self.bm25 = pickle.load(f)
        
        # Load metadata
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            self.doc_ids = metadata['doc_ids']
            self.k1 = metadata.get('k1', 1.5)
            self.b = metadata.get('b', 0.75)
        
        # Load documents
        self.documents = []
        with open(docs_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.documents.append(json.loads(line.strip()))
        
        # Reconstruct tokenized corpus for verification
        self.tokenized_corpus = [
            self._tokenize(doc['text']) for doc in self.documents
        ]

    def query(self, q: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Queries the index with strict validation matching pytest expectations."""
        if self.bm25 is None: 
            raise BM25IndexError("Index not built or loaded")
        
        if top_k <= 0:
            raise BM25IndexError("top_k must be a positive integer")

        if not q or not isinstance(q, str) or not q.strip():
            raise BM25IndexError("Query must be a non-empty string")
            
        tokens = self._tokenize(q)
        if not tokens:
            return []
            
        scores = self.bm25.get_scores(tokens)
        num_docs = len(self.doc_ids)
        top_k_final = min(top_k, num_docs)
        
        top_indices = np.argsort(-scores, kind='stable')[:top_k_final]
        
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            # Check for token overlap to ensure logical relevance
            doc_content = f"{self.documents[idx].get('title', '')} {self.documents[idx].get('text', '')}"
            doc_tokens = set(self._tokenize(doc_content))
            
            if any(t in doc_tokens for t in tokens):
                results.append((self.doc_ids[idx], max(score, 1e-6)))
        
        return results
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Retrieve full document by ID."""
        try:
            idx = self.doc_ids.index(doc_id)
            return self.documents[idx]
        except ValueError:
            return None
    
    def exists(self) -> bool:
        """Check if index exists on disk."""
        bm25_path = self._get_index_path("bm25_model.pkl")
        return bm25_path.exists()
    
    def delete(self) -> None:
        """Delete index directory and all files."""
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)
        self.bm25 = None
        self.doc_ids = []
        self.documents = []
        self.tokenized_corpus = []
    
    def stats(self) -> Dict[str, Any]:
        """Return index statistics."""
        if self.bm25 is None:
            return {'status': 'not_initialized'}
        
        return {
            'status': 'ready',
            'num_documents': len(self.documents),
            'index_dir': str(self.index_dir),
            'k1': self.k1,
            'b': self.b,
            'avg_doc_length': np.mean([len(d) for d in self.tokenized_corpus]) if self.tokenized_corpus else 0
        }
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BM25 Index from JSONL.")
    parser.add_argument("--input", required=True, help="Path to processed JSONL file")
    parser.add_argument("--out_dir", default="data/index/bm25", help="Output directory")
    
    args = parser.parse_args()
    
    # Load processed docs
    print(f"Loading documents from {args.input}...")
    with open(args.input, 'r') as f:
        docs = [json.loads(line) for line in f]
    
    idx = BM25Index(index_dir=args.out_dir)
    idx.build(docs)
    print(f"BM25 index built with {len(docs)} documents in {args.out_dir}")