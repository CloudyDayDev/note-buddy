import pytest
import tempfile
import os
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from embeddings import (
    OpenAIEmbeddingProvider, 
    SentenceTransformersProvider,
    get_default_embedding_provider,
    serialize_embedding,
    deserialize_embedding
)


class TestEmbeddingProviders:
    """Test cases for embedding providers."""
    
    def test_serialize_deserialize_embedding(self):
        """Test embedding serialization and deserialization."""
        original = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        
        # Serialize
        serialized = serialize_embedding(original)
        assert isinstance(serialized, bytes)
        
        # Deserialize
        deserialized = deserialize_embedding(serialized)
        assert isinstance(deserialized, np.ndarray)
        np.testing.assert_array_equal(original, deserialized)
    
    def test_openai_provider_no_api_key(self):
        """Test OpenAI provider initialization without API key."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="OpenAI API key not found"):
                OpenAIEmbeddingProvider()
    
    @patch('embeddings.OpenAI')
    def test_openai_provider_success(self, mock_openai_class):
        """Test successful OpenAI embedding computation."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3, 0.4]
        
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIEmbeddingProvider(api_key="test-key")
        
        # Test embedding computation
        result = provider.compute_embedding("test text")
        
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, [0.1, 0.2, 0.3, 0.4])
        
        # Verify API call
        mock_client.embeddings.create.assert_called_once()
        call_args = mock_client.embeddings.create.call_args
        assert call_args[1]["input"] == "test text"
    
    @patch('embeddings.OpenAI')
    def test_openai_provider_api_error(self, mock_openai_class):
        """Test OpenAI provider handling API errors."""
        mock_client = Mock()
        mock_client.embeddings.create.side_effect = Exception("API Error")
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIEmbeddingProvider(api_key="test-key")
        
        with pytest.raises(Exception, match="Failed to compute OpenAI embedding"):
            provider.compute_embedding("test text")
    
    def test_openai_provider_dimensions(self):
        """Test OpenAI provider dimension reporting."""
        with patch('embeddings.OpenAI'):
            provider = OpenAIEmbeddingProvider(api_key="test-key", model="text-embedding-3-small")
            assert provider.get_dimension() == 1536
            
            provider = OpenAIEmbeddingProvider(api_key="test-key", model="text-embedding-3-large")
            assert provider.get_dimension() == 3072
    
    @patch('embeddings.SentenceTransformer')
    def test_sentence_transformers_provider(self, mock_st_class):
        """Test sentence transformers provider."""
        # Mock model
        mock_model = Mock()
        mock_model.encode.return_value = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        mock_st_class.return_value = mock_model
        
        provider = SentenceTransformersProvider()
        
        # Test embedding computation
        result = provider.compute_embedding("test text")
        
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, [0.1, 0.2, 0.3, 0.4])
        
        # Test dimension
        assert provider.get_dimension() == 4
    
    @patch('embeddings.SentenceTransformer')
    def test_sentence_transformers_error(self, mock_st_class):
        """Test sentence transformers error handling."""
        mock_model = Mock()
        mock_model.encode.side_effect = Exception("Model error")
        mock_st_class.return_value = mock_model
        
        provider = SentenceTransformersProvider()
        
        with pytest.raises(Exception, match="Failed to compute sentence-transformers embedding"):
            provider.compute_embedding("test text")
    
    def test_sentence_transformers_not_installed(self):
        """Test handling when sentence-transformers is not installed."""
        with patch('embeddings.SentenceTransformer', side_effect=ImportError):
            with pytest.raises(ImportError, match="sentence-transformers package not installed"):
                SentenceTransformersProvider()


class TestGetDefaultProvider:
    """Test default provider selection."""
    
    @patch('embeddings.OpenAIEmbeddingProvider')
    @patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'})
    def test_default_provider_openai(self, mock_openai_provider):
        """Test default provider selection with OpenAI API key."""
        mock_provider = Mock()
        mock_openai_provider.return_value = mock_provider
        
        result = get_default_embedding_provider()
        assert result is mock_provider
        mock_openai_provider.assert_called_once()
    
    @patch('embeddings.SentenceTransformersProvider')
    @patch('embeddings.OpenAIEmbeddingProvider', side_effect=ValueError("No API key"))
    @patch.dict('os.environ', {}, clear=True)
    def test_default_provider_sentence_transformers(self, mock_openai_provider, mock_st_provider):
        """Test fallback to sentence transformers."""
        mock_provider = Mock()
        mock_st_provider.return_value = mock_provider
        
        result = get_default_embedding_provider()
        assert result is mock_provider
        mock_st_provider.assert_called_once()
    
    @patch('embeddings.SentenceTransformersProvider', side_effect=ImportError("Not installed"))
    @patch('embeddings.OpenAIEmbeddingProvider', side_effect=ValueError("No API key"))
    @patch.dict('os.environ', {}, clear=True)
    def test_default_provider_none(self, mock_openai_provider, mock_st_provider):
        """Test when no providers are available."""
        result = get_default_embedding_provider()
        assert result is None