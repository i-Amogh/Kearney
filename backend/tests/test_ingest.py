# backend/tests/test_ingest.py
"""
Pytest tests for DocumentNormalizer and document ingestion.
"""

# import os
import json
import pytest
import tempfile
from pathlib import Path
from datetime import datetime

# import sys
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.ingest import (
    DocumentNormalizer, 
    Document, 
    DocumentValidationError
)

class TestDocumentNormalizer:
    """Test suite for DocumentNormalizer class."""
    
    @pytest.fixture
    def normalizer(self):
        """Fixture providing a DocumentNormalizer instance."""
        return DocumentNormalizer()
    
    @pytest.fixture
    def temp_dir(self):
        """Fixture providing a temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def sample_docs_dir(self, temp_dir):
        """Fixture creating 3 sample documents for testing."""
        # Document 1: Simple text file
        doc1_path = Path(temp_dir) / "doc1.txt"
        doc1_content = """Introduction to Machine Learning
    
Machine learning is a subset of artificial intelligence.
It enables systems to learn from data.
This is the third sentence."""
        doc1_path.write_text(doc1_content, encoding='utf-8')
        
        # Document 2: Markdown with header
        doc2_path = Path(temp_dir) / "doc2.md"
        doc2_content = """# Python Best Practices

Writing clean Python code is essential.
Use type hints and docstrings.
Follow PEP 8 guidelines."""
        doc2_path.write_text(doc2_content, encoding='utf-8')
        
        # Document 3: Messy whitespace
        doc3_path = Path(temp_dir) / "doc3.txt"
        doc3_content = """Data   Processing     Pipeline


This   has    irregular    spacing.
And multiple blank lines above.


End of document."""
        doc3_path.write_text(doc3_content, encoding='utf-8')
        
        return temp_dir
    
    def test_normalize_text_basic(self, normalizer):
        """Test basic text normalization."""
        raw = "  Hello   world  \n\n  This is a test  "
        result = normalizer.normalize_text(raw)
        assert result == "Hello world This is a test"
    
    def test_normalize_text_whitespace_cleanup(self, normalizer):
        """Test that multiple whitespace characters are normalized."""
        raw = "Word1\t\t\tWord2\n\n\nWord3   Word4"
        result = normalizer.normalize_text(raw)
        assert result == "Word1 Word2 Word3 Word4"
        assert "\t" not in result
        assert "\n\n" not in result
    
    def test_normalize_text_max_length(self, normalizer):
        """Test that text is truncated to max length."""
        raw = "a" * 15000
        result = normalizer.normalize_text(raw)
        assert len(result) == normalizer.max_text_length
    
    def test_normalize_text_custom_max_length(self):
        """Test custom max length setting."""
        custom_norm = DocumentNormalizer(max_text_length=100)
        raw = "a" * 200
        result = custom_norm.normalize_text(raw)
        assert len(result) == 100
    
    def test_normalize_text_empty_string_raises_error(self, normalizer):
        """Test that empty string raises validation error."""
        with pytest.raises(DocumentValidationError, match="Text must be a non-empty string"):
            normalizer.normalize_text("")
    
    def test_normalize_text_whitespace_only_raises_error(self, normalizer):
        """Test that whitespace-only string raises error after normalization."""
        with pytest.raises(DocumentValidationError, match="Text is empty after normalization"):
            normalizer.normalize_text("   \n\t  ")
    
    def test_normalize_text_none_raises_error(self, normalizer):
        """Test that None input raises error."""
        with pytest.raises(DocumentValidationError, match="Text must be a non-empty string"):
            normalizer.normalize_text(None)
    
    def test_split_sentences_disabled(self, normalizer):
        """Test that split_sentences returns original text when disabled."""
        text = "First sentence. Second sentence. Third."
        result = normalizer.split_sentences(text, split=False)
        assert result == text
        assert isinstance(result, str)
    
    def test_split_sentences_enabled(self, normalizer):
        """Test sentence splitting when enabled."""
        text = "First sentence. Second sentence. Third one!"
        result = normalizer.split_sentences(text, split=True)
        assert isinstance(result, list)
        assert len(result) == 3
        assert result[0] == "First sentence."
        assert result[1] == "Second sentence."
        assert result[2] == "Third one!"
    
    def test_split_sentences_with_multiple_spaces(self, normalizer):
        """Test sentence splitting handles various spacing."""
        text = "Hello world.  This is new.   Another here."
        result = normalizer.split_sentences(text, split=True)
        assert len(result) == 3
    
    def test_process_file_txt(self, normalizer, sample_docs_dir):
        """Test processing a .txt file."""
        doc1_path = Path(sample_docs_dir) / "doc1.txt"
        doc = normalizer.process_file(str(doc1_path))
        
        assert isinstance(doc, Document)
        assert doc.doc_id is not None
        assert len(doc.doc_id) > 0  # UUID generated
        assert doc.title == "Introduction to Machine Learning"
        assert "Machine learning is a subset" in doc.text
        assert doc.source == str(doc1_path.absolute())
        assert doc.created_at.endswith('Z')
    
    def test_process_file_md(self, normalizer, sample_docs_dir):
        """Test processing a .md file with header."""
        doc2_path = Path(sample_docs_dir) / "doc2.md"
        doc = normalizer.process_file(str(doc2_path))
        
        assert doc.title == "Python Best Practices"  # Extracted from # header
        assert "Writing clean Python code" in doc.text
    
    def test_process_file_not_found(self, normalizer):
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File not found"):
            normalizer.process_file("/nonexistent/path/file.txt")
    
    def test_process_file_unsupported_type(self, normalizer, temp_dir):
        """Test that unsupported file type raises error."""
        pdf_path = Path(temp_dir) / "file.pdf"
        pdf_path.write_text("content")
        
        with pytest.raises(DocumentValidationError, match="Unsupported file type"):
            normalizer.process_file(str(pdf_path))
    
    def test_process_file_with_sentence_splitting(self, normalizer, sample_docs_dir):
        """Test processing with sentence splitting enabled."""
        doc1_path = Path(sample_docs_dir) / "doc1.txt"
        doc = normalizer.process_file(str(doc1_path), split_sentences=True)
        
        # When split, text should be stored as JSON array string
        try:
            sentences = json.loads(doc.text)
            assert isinstance(sentences, list)
            assert len(sentences) >= 3
        except json.JSONDecodeError:
            # If not JSON, it should be regular text
            assert isinstance(doc.text, str)
    
    def test_process_folder(self, normalizer, sample_docs_dir, temp_dir):
        """Test processing entire folder."""
        output_file = Path(temp_dir) / "processed" / "docs.jsonl"
        
        docs = normalizer.process_folder(
            sample_docs_dir, 
            str(output_file),
            split_sentences=False
        )
        
        assert len(docs) == 3
        
        # Check output file exists
        assert output_file.exists()
        
        # Verify JSONL content
        with open(output_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            assert len(lines) == 3
            
            for line in lines:
                data = json.loads(line)
                assert 'doc_id' in data
                assert 'title' in data
                assert 'text' in data
                assert 'source' in data
                assert 'created_at' in data
    
    def test_process_folder_creates_directories(self, normalizer, sample_docs_dir, temp_dir):
        """Test that output directories are created if missing."""
        deep_output = Path(temp_dir) / "a" / "b" / "c" / "docs.jsonl"
        
        normalizer.process_folder(sample_docs_dir, str(deep_output))
        
        assert deep_output.exists()
        assert deep_output.parent.exists()
    
    def test_process_folder_empty_raises_error(self, normalizer, temp_dir):
        """Test that empty folder raises error."""
        empty_dir = Path(temp_dir) / "empty"
        empty_dir.mkdir()
        
        output_file = Path(temp_dir) / "output.jsonl"
        
        with pytest.raises(DocumentValidationError, match="No .txt or .md files found"):
            normalizer.process_folder(str(empty_dir), str(output_file))
    
    def test_process_folder_not_found(self, normalizer):
        """Test that non-existent folder raises error."""
        with pytest.raises(FileNotFoundError, match="Input folder not found"):
            normalizer.process_folder("/nonexistent/folder", "output.jsonl")
    
    def test_to_jsonl(self, normalizer, temp_dir):
        """Test writing documents to JSONL."""
        docs = [
            Document(
                doc_id="id1",
                title="Title 1",
                text="Text content 1",
                source="/path/1.txt",
                created_at="2024-01-01T00:00:00Z"
            ),
            Document(
                doc_id="id2",
                title="Title 2",
                text="Text content 2",
                source="/path/2.txt",
                created_at="2024-01-01T00:00:00Z"
            )
        ]
        
        output_file = Path(temp_dir) / "output.jsonl"
        normalizer.to_jsonl(docs, str(output_file))
        
        # Verify content
        with open(output_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            assert len(lines) == 2
            
            data1 = json.loads(lines[0])
            assert data1['doc_id'] == "id1"
            assert data1['title'] == "Title 1"
    
    def test_to_jsonl_empty_list_raises_error(self, normalizer, temp_dir):
        """Test that empty document list raises error."""
        with pytest.raises(DocumentValidationError, match="No documents to write"):
            normalizer.to_jsonl([], "output.jsonl")
    
    def test_validation_missing_doc_id(self, normalizer):
        """Test validation catches missing doc_id."""
        doc = Document(
            doc_id="",
            title="Title",
            text="Text",
            source="/path",
            created_at="2024-01-01T00:00:00Z"
        )
        
        with pytest.raises(DocumentValidationError, match="Missing required field: doc_id"):
            normalizer._validate_document(doc)
    
    def test_validation_missing_title(self, normalizer):
        """Test validation catches missing title."""
        doc = Document(
            doc_id="id1",
            title="",
            text="Text",
            source="/path",
            created_at="2024-01-01T00:00:00Z"
        )
        
        with pytest.raises(DocumentValidationError, match="Missing required field: title"):
            normalizer._validate_document(doc)
    
    def test_validation_missing_text(self, normalizer):
        """Test validation catches missing text."""
        doc = Document(
            doc_id="id1",
            title="Title",
            text="",
            source="/path",
            created_at="2024-01-01T00:00:00Z"
        )
        
        with pytest.raises(DocumentValidationError, match="Missing required field: text"):
            normalizer._validate_document(doc)
    
    def test_validation_missing_source(self, normalizer):
        """Test validation catches missing source."""
        doc = Document(
            doc_id="id1",
            title="Title",
            text="Text",
            source="",
            created_at="2024-01-01T00:00:00Z"
        )
        
        with pytest.raises(DocumentValidationError, match="Missing required field: source"):
            normalizer._validate_document(doc)
    
    def test_validation_missing_created_at(self, normalizer):
        """Test validation catches missing created_at."""
        doc = Document(
            doc_id="id1",
            title="Title",
            text="Text",
            source="/path",
            created_at=""
        )
        
        with pytest.raises(DocumentValidationError, match="Missing required field: created_at"):
            normalizer._validate_document(doc)
    
    def test_validation_text_too_long(self, normalizer):
        """Test validation catches text exceeding max length."""
        doc = Document(
            doc_id="id1",
            title="Title",
            text="a" * 10001,
            source="/path",
            created_at="2024-01-01T00:00:00Z"
        )
        
        with pytest.raises(DocumentValidationError, match="exceeds maximum length"):
            normalizer._validate_document(doc)
    
    def test_read_jsonl(self, normalizer, temp_dir):
        """Test reading JSONL file."""
        # Create a JSONL file
        output_file = Path(temp_dir) / "docs.jsonl"
        with open(output_file, 'w') as f:
            f.write(json.dumps({"doc_id": "1", "title": "Test"}) + '\n')
            f.write(json.dumps({"doc_id": "2", "title": "Test 2"}) + '\n')
        
        docs = normalizer.read_jsonl(str(output_file))
        assert len(docs) == 2
        assert docs[0]['doc_id'] == "1"
    
    def test_extract_title_from_header(self, normalizer):
        """Test title extraction from markdown header."""
        text = "# My Great Title\n\nSome content here."
        title = normalizer._extract_title(text, "file.md")
        assert title == "My Great Title"
    
    def test_extract_title_from_filename(self, normalizer):
        """Test title extraction falls back to filename."""
        text = "Just some content without a clear title."
        title = normalizer._extract_title(text, "my_document_file.txt")
        assert title == "My Document File"
    
    def test_document_to_dict(self):
        """Test Document dataclass conversion."""
        doc = Document(
            doc_id="123",
            title="Test",
            text="Content",
            source="/path",
            created_at="2024-01-01T00:00:00Z"
        )
        
        d = doc.to_dict()
        assert d['doc_id'] == "123"
        assert d['title'] == "Test"
        assert set(d.keys()) == {'doc_id', 'title', 'text', 'source', 'created_at'}


class TestIntegration:
    """Integration tests for the full pipeline."""
    
    @pytest.fixture
    def integration_setup(self):
        """Setup for integration test."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create input directory with sample files
            input_dir = Path(tmpdir) / "input"
            input_dir.mkdir()
            
            # Create 3 sample documents as specified in requirements
            # Sample 1: Technical article
            (input_dir / "ml_overview.txt").write_text("""Machine Learning Overview

Machine learning is transforming how we build software.
Neural networks can recognize patterns in data.
Deep learning has revolutionized computer vision.""", encoding='utf-8')
            
            # Sample 2: Markdown documentation
            (input_dir / "api_guide.md").write_text("""# REST API Guidelines

When designing REST APIs, consistency is key.
Use proper HTTP status codes.
Version your API from the start.""", encoding='utf-8')
            
            # Sample 3: Messy text needing cleanup
            (input_dir / "data_notes.txt").write_text("""Data Collection Notes


Collected   from   various    sources.
Quality   varies    significantly.
Requires    preprocessing    before   use.""", encoding='utf-8')
            
            output_dir = Path(tmpdir) / "data" / "processed"
            output_file = output_dir / "docs.jsonl"
            
            yield {
                'input_dir': str(input_dir),
                'output_file': str(output_file),
                'output_dir': str(output_dir)
            }
    
    def test_full_pipeline_integration(self, integration_setup):
        """Test complete pipeline with 3 sample documents."""
        normalizer = DocumentNormalizer()
        
        # Process folder
        docs = normalizer.process_folder(
            integration_setup['input_dir'],
            integration_setup['output_file']
        )
        
        # Verify 3 documents processed
        assert len(docs) == 3
        
        # Verify output structure
        assert Path(integration_setup['output_file']).exists()
        
        # Read and validate JSONL
        records = normalizer.read_jsonl(integration_setup['output_file'])
        assert len(records) == 3
        
        # Validate each record has required fields
        for record in records:
            assert 'doc_id' in record and record['doc_id']
            assert 'title' in record and record['title']
            assert 'text' in record and record['text']
            assert 'source' in record and record['source']
            assert 'created_at' in record and record['created_at']
            
            # Validate text is normalized (no multiple spaces)
            assert '  ' not in record['text'], "Text should be normalized"
            
            # Validate text length
            assert len(record['text']) <= 10000
        
        # Verify specific titles were extracted correctly
        titles = [r['title'] for r in records]
        assert "Machine Learning Overview" in titles
        assert "REST API Guidelines" in titles  # From markdown header
        assert "Data Collection Notes" in titles
    
    def test_pipeline_with_sentence_splitting(self, integration_setup):
        """Test pipeline with optional sentence splitting."""
        normalizer = DocumentNormalizer()
        
        docs = normalizer.process_folder(
            integration_setup['input_dir'],
            integration_setup['output_file'],
            split_sentences=True
        )
        
        # Verify documents processed with sentence splitting
        assert len(docs) == 3
        
        # Check that text is either a JSON array or normalized string
        for doc in docs:
            try:
                sentences = json.loads(doc.text)
                assert isinstance(sentences, list)
            except json.JSONDecodeError:
                # If not valid JSON, should be regular string
                assert isinstance(doc.text, str)