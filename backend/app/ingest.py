# backend/app/ingest.py
"""
Document ingestion and normalization module.
Handles processing of .txt and .md files into structured JSONL format.
"""

import os
import re
import json
import uuid
# import glob
import uuid
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Optional, Union
from dataclasses import dataclass, asdict


@dataclass
class Document:
    """Represents a processed document."""
    doc_id: str
    title: str
    text: str
    source: str
    created_at: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


class DocumentValidationError(Exception):
    """Raised when document validation fails."""
    pass


class DocumentNormalizer:
    """
    Normalizes raw text documents into structured format.
    
    Features:
    - Whitespace cleanup and normalization
    - Text length limiting (max 10000 chars)
    - Sentence splitting (optional)
    - JSONL output generation
    - Field validation
    """
    
    MAX_TEXT_LENGTH = 10000
    
    def __init__(self, max_text_length: int = MAX_TEXT_LENGTH):
        """
        Initialize the normalizer.
        
        Args:
            max_text_length: Maximum characters allowed in text field
        """
        self.max_text_length = max_text_length
        
    def normalize_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Operations:
        - Strip leading/trailing whitespace
        - Normalize internal whitespace (multiple spaces/tabs/newlines → single space)
        - Truncate to max_text_length
        
        Args:
            text: Raw text content
            
        Returns:
            Normalized text string
            
        Raises:
            DocumentValidationError: If text is empty after normalization
        """
        if not text or not isinstance(text, str):
            raise DocumentValidationError("Text must be a non-empty string")
            
        # Strip leading/trailing whitespace
        text = text.strip()
        
        # Normalize internal whitespace: multiple spaces/tabs/newlines → single space
        text = re.sub(r'\s+', ' ', text)
        
        # Truncate if exceeds max length
        if len(text) > self.max_text_length:
            text = text[:self.max_text_length]
            
        if not text:
            raise DocumentValidationError("Text is empty after normalization")
            
        return text
    
    def split_sentences(self, text: str, split: bool = False) -> Union[str, List[str]]:
        """
        Optionally split text into sentences.
        
        Args:
            text: Normalized text
            split: If True, return list of sentences; if False, return original text
            
        Returns:
            Either original text string or list of sentence strings
            
        Note:
            Simple sentence splitting on period + space/capital letter.
            Not linguistically perfect but functional for basic use.
        """
        if not split:
            return text
            
        # Simple sentence splitting: split on period followed by space and capital
        # or period at end of string
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$', text)
        # Filter out empty strings
        return [s.strip() for s in sentences if s.strip()]
    
    def _extract_title(self, text: str, filename: str) -> str:
        """
        Extract title from document text or filename.
        
        Strategy:
        1. First line if it looks like a title (short, not all lowercase)
        2. Filename without extension if no good title found
        
        Args:
            text: Document text
            filename: Original filename
            
        Returns:
            Extracted title string
        """
        lines = text.split('\n')
        
        # Try first non-empty line
        for line in lines[:3]:  # Check first 3 lines
            line = line.strip()
            # Heuristic: if line is short (< 100 chars) and has some uppercase or is marked as header
            if line and len(line) < 100 and not line.endswith('.'):
                # Check if it looks like a markdown header
                if line.startswith('#'):
                    return line.lstrip('#').strip()
                # Or if it's title case or has no lowercase (likely a title)
                if line.istitle() or (any(c.isupper() for c in line) and not line.islower()):
                    return line
        
        # Fallback to filename without extension
        return Path(filename).stem.replace('_', ' ').replace('-', ' ').title()
    
    def _validate_document(self, doc: Document) -> None:
        """
        Validate document has all required fields.
        
        Args:
            doc: Document to validate
            
        Raises:
            DocumentValidationError: If any required field is missing or invalid
        """
        required_fields = ['doc_id', 'title', 'text', 'source', 'created_at']
        
        for field in required_fields:
            value = getattr(doc, field, None)
            if value is None or value == '':
                raise DocumentValidationError(f"Missing required field: {field}")
            
            if field == 'doc_id' and not isinstance(value, str):
                raise DocumentValidationError(f"Field {field} must be a string")
                
        # Validate text length
        if len(doc.text) > self.max_text_length:
            raise DocumentValidationError(
                f"Text exceeds maximum length of {self.max_text_length} characters"
            )
    
    def process_file(self, file_path: str, split_sentences: bool = False) -> Document:
        """
        Process a single text or markdown file.
        
        Args:
            file_path: Path to .txt or .md file
            split_sentences: Whether to split text into sentences
            
        Returns:
            Processed Document object
            
        Raises:
            FileNotFoundError: If file doesn't exist
            DocumentValidationError: If validation fails
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        if path.suffix.lower() not in ['.txt', '.md']:
            raise DocumentValidationError(f"Unsupported file type: {path.suffix}")
        
        # Read file content
        try:
            with open(path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(path, 'r', encoding='latin-1') as f:
                raw_text = f.read()
        
        # Normalize text
        normalized_text = self.normalize_text(raw_text)
        
        # Optionally split sentences
        processed_text = self.split_sentences(normalized_text, split_sentences)
        if isinstance(processed_text, list):
            # Join back for storage, or store as JSON string
            processed_text = json.dumps(processed_text)
        
        # Extract title
        title = self._extract_title(raw_text, path.name)
        
        # Create document
        doc = Document(
            doc_id=str(uuid.uuid4()),
            title=title,
            text=processed_text if isinstance(processed_text, str) else normalized_text,
            source=str(path.absolute()),
            created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        )
        
        # Validate
        self._validate_document(doc)
        
        return doc
    
    def process_folder(self, input_folder: str, output_path_str: str,split_sentences: bool = False,pattern: str = "*.{txt,md}") -> List[Document]:
        """
        Process all .txt and .md files in a folder.
        
        Args:
            input_folder: Path to folder containing documents
            output_file: Path for output JSONL file
            split_sentences: Whether to split text into sentences
            pattern: Glob pattern for matching files
            
        Returns:
            List of processed Document objects
            
        Raises:
            FileNotFoundError: If input folder doesn't exist
            DocumentValidationError: If document validation fails
        """
        input_path = Path(input_folder)

        output_file = Path(output_path_str)

        if not input_path.exists() or not input_path.is_dir():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")

        if output_file.is_dir():
            output_file = output_file / "docs.jsonl"
            print(f"Note: Output path was a directory. Saving to {output_file}")
        
        # Find all matching files
        # Support both .txt and .md
        files = []
        for ext in ['txt', 'md']:
            files.extend(input_path.glob(f"*.{ext}"))
            files.extend(input_path.glob(f"**/*.{ext}"))  # Recursive
        
        # Remove duplicates and sort
        files = sorted(set(files))
        
        if not files:
            raise DocumentValidationError(f"No .txt or .md files found in {input_folder}")
        
        documents = []
        
        for file_path in files:
            try:
                doc = self.process_file(str(file_path), split_sentences)
                documents.append(doc)
            except Exception as e:
                print(f"Warning: Failed to process {file_path}: {e}")
                continue
        
        if not documents:
            raise DocumentValidationError("No documents were successfully processed")
        
        # Ensure output directory exists
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write to JSONL
        with open(output_file, 'w', encoding='utf-8') as f:
            for doc in documents:
                f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + '\n')
        
        return documents
    
    def to_jsonl(self, documents: List[Document], output_file: str) -> None:
        """
        Write documents to JSONL file.
        
        Args:
            documents: List of Document objects
            output_file: Output file path
        """
        if not documents:
            raise DocumentValidationError("No documents to write")
            
        # Ensure output directory exists
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for doc in documents:
                self._validate_document(doc)
                f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + '\n')
    
    @staticmethod
    def read_jsonl(file_path: str) -> List[Dict]:
        """
        Read documents from JSONL file.
        
        Args:
            file_path: Path to JSONL file
            
        Returns:
            List of document dictionaries
        """
        documents = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    documents.append(json.loads(line))
        return documents
    
# Prompt 2 Edit
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest raw text/md files into JSONL.")
    parser.add_argument("--input", required=True, help="Folder containing raw files")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument("--split", action="store_true", help="Enable sentence splitting")
    
    args = parser.parse_args()
    normalizer = DocumentNormalizer()
    normalizer.process_folder(args.input, args.out, args.split)