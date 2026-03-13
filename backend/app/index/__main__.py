# backend/app/index/__main__.py
import argparse
import json
import os
import sys
from pathlib import Path

# Ensure the parent directory is in sys.path for internal imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.index.index import BM25Index
from app.index.vector_index import VectorIndex

def main():
    parser = argparse.ArgumentParser(description="Build all search indexes.")
    parser.add_argument("--input", required=True, help="Path to processed JSONL file")
    parser.add_argument("--bm25_dir", default="data/index/bm25", help="BM25 output directory")
    parser.add_argument("--vector_dir", default="data/index/vector", help="Vector output directory")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    print(f"Loading documents from {args.input}...")
    with open(args.input, 'r', encoding='utf-8') as f:
        docs = [json.loads(line) for line in f if line.strip()]
    
    print(f"Loaded {len(docs)} documents.")

    # Build BM25 Index
    print("\n🔍 Building BM25 Index...")
    bm25 = BM25Index(index_dir=args.bm25_dir)
    bm25.build(docs)
    print(f"BM25 index ready.")

    # Build Vector Index
    print("\nBuilding Vector Index (FAISS)...")
    vector = VectorIndex(index_dir=args.vector_dir)
    vector.build(docs)
    print(f"Vector index ready.")

    print("\nAll indexes built successfully.")

if __name__ == "__main__":
    main()