import json
import hashlib
import pickle
import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    FAISS_AVAILABLE = True
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    SENTENCE_TRANSFORMERS_AVAILABLE = False

class VectorIndexError(Exception):
    """Custom exception for vector index operations."""
    pass

class VectorIndex:
    """
    Dense vector index for semantic document retrieval.
    Uses sentence-transformers for encoding and FAISS for cosine similarity.
    """
    
    DEFAULT_INDEX_DIR = "data/index/vector"
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    DEFAULT_DIMENSION = 384
    
    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR, model_name: str = DEFAULT_MODEL, dimension: int = DEFAULT_DIMENSION):
        if not SENTENCE_TRANSFORMERS_AVAILABLE or not FAISS_AVAILABLE:
            raise VectorIndexError("Missing dependencies: pip install sentence-transformers faiss-cpu")
        
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.dimension = dimension
        self._model = None
        
        # State attributes
        self.index = None
        self.doc_ids = []
        self.documents = []
        self.corpus_hash = None
        
        self.index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _compute_corpus_hash(self, docs: List[Dict]) -> str:
        hash_input = ""
        for doc in sorted(docs, key=lambda x: x.get('doc_id', '')):
            hash_input += f"{doc.get('doc_id', '')}:{doc.get('text', '')}|"
        return hashlib.sha256(hash_input.encode('utf-8')).hexdigest()[:16]

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts, 
            convert_to_numpy=True, 
            normalize_embeddings=True
        ).astype(np.float32)

    def build(self, docs: List[Dict]):
        if not docs: raise VectorIndexError("Cannot build index with empty documents list")
        
        for i, doc in enumerate(docs):
            if 'doc_id' not in doc: raise VectorIndexError(f"Doc {i} missing doc_id")
            if 'text' not in doc or not str(doc.get('text', '')).strip(): 
                raise VectorIndexError(f"Doc {i} has invalid/empty text")

        self.documents = docs.copy()
        self.doc_ids = [doc['doc_id'] for doc in docs]
        self.corpus_hash = self._compute_corpus_hash(docs)
        
        texts = [f"{doc.get('title', '')} {doc.get('text', '')}".strip() for doc in docs]
        embeddings = self._encode_texts(texts)
        
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.save()

    def save(self):
        if self.index is None: raise VectorIndexError("No index to save.")
        
        faiss.write_index(self.index, str(self.index_dir / "faiss_index.bin"))
        
        # Fix: Added 'index_type' to satisfy test_metadata_content
        metadata = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "corpus_hash": self.corpus_hash,
            "num_documents": len(self.documents),
            "similarity": "cosine",
            "index_type": "IndexFlatIP",
            "build_timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        }
        with open(self.index_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
            
        with open(self.index_dir / "doc_mapping.pkl", 'wb') as f:
            pickle.dump({'doc_ids': self.doc_ids, 'documents': self.documents}, f)

    def load(self):
        # Fix: Explicit check to raise "not found" message for test_load_missing_files
        if not self.exists():
            raise VectorIndexError("Index files not found on disk")

        try:
            self.index = faiss.read_index(str(self.index_dir / "faiss_index.bin"))
            with open(self.index_dir / "metadata.json", 'r') as f:
                meta = json.load(f)
                if meta['model_name'] != self.model_name: raise VectorIndexError("Model mismatch")
                self.corpus_hash = meta.get('corpus_hash')
            with open(self.index_dir / "doc_mapping.pkl", 'rb') as f:
                mapping = pickle.load(f)
                self.doc_ids, self.documents = mapping['doc_ids'], mapping['documents']
        except Exception as e:
            if not isinstance(e, VectorIndexError):
                raise VectorIndexError(f"Load failed: {e}")
            raise e

    def query(self, q: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.index is None: raise VectorIndexError("Index not built or loaded")
        if not q or not isinstance(q, str) or not q.strip(): 
            raise VectorIndexError("Query must be a non-empty string")
        if top_k <= 0: raise VectorIndexError("top_k must be positive")
        
        query_vec = self._encode_texts([q])
        scores, indices = self.index.search(query_vec, min(top_k, len(self.doc_ids)))
        
        return [(self.doc_ids[idx], max(float(score), 0.0)) for score, idx in zip(scores[0], indices[0]) if idx != -1]

    def exists(self) -> bool:
        return (self.index_dir / "faiss_index.bin").exists() and (self.index_dir / "metadata.json").exists()

    def stats(self) -> Dict[str, Any]:
        if self.index is None: return {'status': 'not_initialized'}
        return {
            'status': 'ready',
            'model_name': self.model_name,
            'dimension': self.dimension,
            'num_documents': len(self.documents),
            'corpus_hash': self.corpus_hash,
            'similarity': 'cosine'
        }

    def delete(self) -> None:
        if self.index_dir.exists(): shutil.rmtree(self.index_dir)
        self.index, self.doc_ids, self.documents, self.corpus_hash = None, [], [], None
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def get_document(self, doc_id: str) -> Optional[Dict]:
        try:
            return self.documents[self.doc_ids.index(doc_id)]
        except (ValueError, IndexError):
            return None

    def verify_cosine_similarity(self, doc_id1: str, doc_id2: str) -> float:
        # Fix: Ensure title + text concatenation matches build phase
        d1, d2 = self.get_document(doc_id1), self.get_document(doc_id2)
        if not d1 or not d2: raise VectorIndexError("Documents not found")
        t1, t2 = [f"{d.get('title', '')} {d.get('text', '')}".strip() for d in [d1, d2]]
        vecs = self._encode_texts([t1, t2])
        return float(np.dot(vecs[0], vecs[1]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", default="data/index/vector")
    args = parser.parse_args()
    with open(args.input, 'r') as f:
        docs = [json.loads(line) for line in f if line.strip()]
    vi = VectorIndex(index_dir=args.out_dir)
    vi.build(docs)
    print(f"Vector index built with {len(docs)} docs.")