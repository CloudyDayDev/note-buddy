import pytest
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from database import Database, Note
from semantic_search import SemanticSearchManager


class TestSemanticSearchManager:
    """Test cases for semantic search manager."""
    
    def setup_method(self):
        """Create a temporary database for each test."""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.db = Database(self.temp_db.name)
        
        # Create some test notes
        self.note1 = Note(
            summary="Machine learning algorithms for data analysis",
            original="Discussion about ML algorithms",
            tags="ml,data,analysis",
            status="saved"
        )
        self.note2 = Note(
            summary="Python programming best practices",
            original="Talk about Python coding standards",
            tags="python,programming,coding",
            status="saved"
        )
        self.note3 = Note(
            summary="Database optimization techniques",
            original="Database performance discussion",
            tags="database,performance,optimization",
            status="saved"
        )
        
        self.db.save_note(self.note1)
        self.db.save_note(self.note2)
        self.db.save_note(self.note3)
    
    def teardown_method(self):
        """Clean up temporary database after each test."""
        os.unlink(self.temp_db.name)
    
    def test_init_without_embedding_provider(self):
        """Test initialization without embedding provider."""
        with patch('semantic_search.get_default_embedding_provider', return_value=None):
            manager = SemanticSearchManager(self.db)
            
            assert manager.embedding_provider is None
            assert manager.vector_store is None
    
    @patch('semantic_search.get_default_embedding_provider')
    @patch('semantic_search.FAISSVectorStore')
    def test_init_with_embedding_provider(self, mock_vector_store_class, mock_get_provider):
        """Test initialization with embedding provider."""
        mock_provider = Mock()
        mock_get_provider.return_value = mock_provider
        
        mock_vector_store = Mock()
        mock_vector_store_class.return_value = mock_vector_store
        
        manager = SemanticSearchManager(self.db)
        
        assert manager.embedding_provider is mock_provider
        assert manager.vector_store is mock_vector_store
        mock_vector_store_class.assert_called_once_with(self.db, mock_provider)
    
    def test_keyword_search(self):
        """Test pure keyword search."""
        manager = SemanticSearchManager(self.db, embedding_provider=None)
        
        # Search for "python"
        results = manager.search("python", limit=10, semantic_weight=0.0)
        
        assert len(results) == 1
        note, score, search_type = results[0]
        assert note.id == self.note2.id
        assert search_type == "keyword"
        assert 0 < score <= 1.0
    
    def test_keyword_score_calculation(self):
        """Test keyword search scoring."""
        manager = SemanticSearchManager(self.db, embedding_provider=None)
        
        # Test scoring for different match types
        score = manager._calculate_keyword_score(self.note2, "python")
        assert score > 0.5  # Should have high score for summary match
        
        score = manager._calculate_keyword_score(self.note2, "programming")
        assert score > 0  # Should have some score for tag match
        
        score = manager._calculate_keyword_score(self.note2, "nonexistent")
        assert score == 0  # Should have zero score for no match
    
    @patch('semantic_search.FAISSVectorStore')
    def test_semantic_search(self, mock_vector_store_class):
        """Test semantic search."""
        # Setup mock vector store
        mock_vector_store = Mock()
        mock_vector_store.search_similar.return_value = [
            (self.note1, 0.9),
            (self.note3, 0.7)
        ]
        mock_vector_store_class.return_value = mock_vector_store
        
        # Setup mock embedding provider
        mock_provider = Mock()
        
        manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
        
        # Perform semantic search
        results = manager.search("machine learning", limit=10, semantic_weight=1.0)
        
        assert len(results) == 2
        note1, score1, search_type1 = results[0]
        note2, score2, search_type2 = results[1]
        
        assert note1.id == self.note1.id
        assert score1 == 0.9
        assert search_type1 == "semantic"
        
        assert note2.id == self.note3.id
        assert score2 == 0.7
        assert search_type2 == "semantic"
    
    @patch('semantic_search.FAISSVectorStore')
    def test_hybrid_search(self, mock_vector_store_class):
        """Test hybrid semantic + keyword search."""
        # Setup mock vector store
        mock_vector_store = Mock()
        mock_vector_store.search_similar.return_value = [
            (self.note1, 0.8)  # High semantic similarity
        ]
        mock_vector_store_class.return_value = mock_vector_store
        
        mock_provider = Mock()
        manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
        
        # Search for "python" (should find semantic + keyword matches)
        results = manager.search("python", limit=10, semantic_weight=0.5)
        
        # Should combine results from both search methods
        assert len(results) >= 1
        
        # Check that we get hybrid search type
        for note, score, search_type in results:
            if search_type == "hybrid":
                assert 0 < score <= 1.0
                break
        else:
            pytest.fail("No hybrid results found")
    
    @patch('semantic_search.FAISSVectorStore')
    def test_add_note_to_index(self, mock_vector_store_class):
        """Test adding note to search index."""
        mock_vector_store = Mock()
        mock_vector_store_class.return_value = mock_vector_store
        
        mock_provider = Mock()
        manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
        
        # Add note to index
        manager.add_note_to_index(self.note1)
        
        # Verify vector store was called
        mock_vector_store.add_note.assert_called_once_with(self.note1)
    
    @patch('semantic_search.FAISSVectorStore')
    def test_rebuild_index(self, mock_vector_store_class):
        """Test rebuilding search index."""
        mock_vector_store = Mock()
        mock_vector_store.rebuild_index.return_value = None
        mock_vector_store_class.return_value = mock_vector_store
        
        mock_provider = Mock()
        manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
        
        # Rebuild index
        result = manager.rebuild_index(force=True)
        
        assert result is True
        mock_vector_store.rebuild_index.assert_called_once_with(force=True)
    
    @patch('semantic_search.FAISSVectorStore')
    def test_get_search_stats(self, mock_vector_store_class):
        """Test getting search statistics."""
        mock_vector_store = Mock()
        mock_vector_store.get_stats.return_value = {
            "total_vectors": 100,
            "dimension": 384
        }
        mock_vector_store_class.return_value = mock_vector_store
        
        mock_provider = Mock()
        manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
        
        stats = manager.get_search_stats()
        
        assert "embedding_provider" in stats
        assert "vector_store_available" in stats
        assert "total_notes" in stats
        assert stats["total_vectors"] == 100
        assert stats["dimension"] == 384
    
    def test_search_fallback_on_error(self):
        """Test search fallback when semantic search fails."""
        # Create manager with mock provider that will fail
        mock_provider = Mock()
        
        with patch('semantic_search.FAISSVectorStore') as mock_vs_class:
            mock_vector_store = Mock()
            mock_vector_store.search_similar.side_effect = Exception("Search failed")
            mock_vs_class.return_value = mock_vector_store
            
            manager = SemanticSearchManager(self.db, embedding_provider=mock_provider)
            
            # Should fallback to keyword search
            results = manager.search("python", limit=10, semantic_weight=1.0)
            
            # Should still get results from keyword fallback
            assert len(results) == 1
            note, score, search_type = results[0]
            assert note.id == self.note2.id
            assert search_type == "keyword"