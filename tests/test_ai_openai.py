import pytest
import json
from unittest.mock import Mock, patch
from ai.openai_provider import OpenAIProvider, generate_summary_from_conversation


class TestOpenAIProvider:
    """Test cases for OpenAI provider."""
    
    def test_init_without_api_key(self):
        """Test initialization without API key should raise error."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="OpenAI API key not found"):
                OpenAIProvider()
    
    def test_init_with_api_key(self):
        """Test initialization with API key."""
        with patch('ai.openai_provider.OpenAI'):
            provider = OpenAIProvider(api_key="test-key")
            assert provider.api_key == "test-key"
            assert provider.model == "gpt-3.5-turbo"
    
    @patch('ai.openai_provider.OpenAI')
    def test_generate_summary_success(self, mock_openai_class):
        """Test successful summary generation."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = json.dumps({
            "summary": "Test summary",
            "action_items": ["Do something"],
            "decisions": ["Decided to test"],
            "tags": ["test", "mock"],
            "references": ["https://example.com"]
        })
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIProvider(api_key="test-key")
        result = provider.generate_summary_from_conversation("Test conversation", "https://example.com")
        
        assert result["summary"] == "Test summary"
        assert result["action_items"] == ["Do something"]
        assert result["decisions"] == ["Decided to test"]
        assert result["tags"] == ["test", "mock"]
        assert result["references"] == ["https://example.com"]
        
        # Verify API was called correctly
        mock_client.chat.completions.create.assert_called_once()
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "gpt-3.5-turbo"
        assert len(call_args[1]["messages"]) == 2
    
    @patch('ai.openai_provider.OpenAI')
    def test_generate_summary_invalid_json(self, mock_openai_class):
        """Test handling of invalid JSON response."""
        # Mock OpenAI response with invalid JSON
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Invalid JSON response"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIProvider(api_key="test-key")
        result = provider.generate_summary_from_conversation("Test conversation")
        
        # Should handle gracefully with fallback
        assert "Invalid JSON response" in result["summary"]
        assert result["action_items"] == []
        assert result["decisions"] == []
        assert result["tags"] == ["conversation"]
        assert result["references"] == []
    
    @patch('ai.openai_provider.OpenAI')
    def test_generate_summary_api_error(self, mock_openai_class):
        """Test handling of API errors."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIProvider(api_key="test-key")
        
        with pytest.raises(Exception, match="Failed to generate summary"):
            provider.generate_summary_from_conversation("Test conversation")
    
    @patch('ai.openai_provider.OpenAI')
    def test_rewrite_summary_success(self, mock_openai_class):
        """Test successful summary rewriting."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Rewritten summary"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIProvider(api_key="test-key")
        result = provider.rewrite_summary("Original summary", "make it shorter")
        
        assert result == "Rewritten summary"
        
        # Verify API was called correctly
        mock_client.chat.completions.create.assert_called_once()
        call_args = mock_client.chat.completions.create.call_args
        assert "Original summary" in call_args[1]["messages"][1]["content"]
        assert "make it shorter" in call_args[1]["messages"][1]["content"]
    
    @patch('ai.openai_provider.OpenAI')
    def test_rewrite_summary_api_error(self, mock_openai_class):
        """Test handling of API errors in rewrite."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai_class.return_value = mock_client
        
        provider = OpenAIProvider(api_key="test-key")
        
        with pytest.raises(Exception, match="Failed to rewrite summary"):
            provider.rewrite_summary("Original", "instruction")


class TestGenerateSummaryFunction:
    """Test the convenience function."""
    
    @patch('ai.openai_provider.OpenAIProvider')
    def test_generate_summary_with_provider(self, mock_provider_class):
        """Test the convenience function with OpenAI provider."""
        mock_provider = Mock()
        mock_provider.generate_summary_from_conversation.return_value = {
            "summary": "Test",
            "action_items": [],
            "decisions": [],
            "tags": ["test"],
            "references": []
        }
        mock_provider_class.return_value = mock_provider
        
        result = generate_summary_from_conversation("Test conversation", "https://example.com")
        
        assert result["summary"] == "Test"
        mock_provider.generate_summary_from_conversation.assert_called_once_with(
            "Test conversation", "https://example.com"
        )
    
    @patch('ai.openai_provider.OpenAIProvider')
    def test_generate_summary_no_api_key(self, mock_provider_class):
        """Test fallback when no API key is configured."""
        mock_provider_class.side_effect = ValueError("No API key")
        
        result = generate_summary_from_conversation("Test conversation", "https://example.com")
        
        # Should return fallback response
        assert "Conversation summary" in result["summary"]
        assert "25 characters" in result["summary"]  # Length of "Test conversation"
        assert result["action_items"] == []
        assert result["decisions"] == []
        assert result["tags"] == ["conversation"]
        assert result["references"] == ["https://example.com"]