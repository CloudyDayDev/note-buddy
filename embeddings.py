"""
Embedding providers for semantic search in NoteBuddy.

This module provides a pluggable interface for different embedding providers
including OpenAI embeddings and local sentence-transformers models.
"""

import os
import numpy as np
from typing import List, Optional, Protocol
from abc import ABC, abstractmethod
import pickle


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers."""
    
    @abstractmethod
    def compute_embedding(self, text: str) -> np.ndarray:
        """Compute embedding vector for given text."""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get the dimension of embeddings produced by this provider."""
        pass


class OpenAIEmbeddingProvider:
    """OpenAI-based embedding provider."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = OpenAI(api_key=self.api_key)
        
        # Model dimensions
        self._dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536
        }
    
    def compute_embedding(self, text: str) -> np.ndarray:
        """Compute embedding using OpenAI API."""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text.replace("\n", " ")  # OpenAI recommends replacing newlines
            )
            
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding
            
        except Exception as e:
            raise Exception(f"Failed to compute OpenAI embedding: {str(e)}")
    
    def get_dimension(self) -> int:
        """Get embedding dimension for the model."""
        return self._dimensions.get(self.model, 1536)


class SentenceTransformersProvider:
    """Local sentence-transformers embedding provider."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers package not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        self.model = None
        self._dimension = None
    
    def _load_model(self):
        """Lazy load the model to avoid startup delay."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            
            # Get dimension by encoding a test string
            test_embedding = self.model.encode("test")
            self._dimension = len(test_embedding)
    
    def compute_embedding(self, text: str) -> np.ndarray:
        """Compute embedding using sentence-transformers."""
        self._load_model()
        
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.astype(np.float32)
            
        except Exception as e:
            raise Exception(f"Failed to compute sentence-transformers embedding: {str(e)}")
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        if self._dimension is None:
            self._load_model()
        return self._dimension


def get_default_embedding_provider() -> Optional[EmbeddingProvider]:
    """
    Get the default embedding provider based on available configuration.
    
    Priority:
    1. OpenAI (if API key is available)
    2. Sentence Transformers (if package is available)
    3. None (fallback to keyword search)
    """
    
    # Try OpenAI first
    try:
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIEmbeddingProvider()
    except (ValueError, ImportError):
        pass
    
    # Try sentence transformers
    try:
        return SentenceTransformersProvider()
    except ImportError:
        pass
    
    # No embedding provider available
    return None


def serialize_embedding(embedding: np.ndarray) -> bytes:
    """Serialize numpy array to bytes for database storage."""
    return pickle.dumps(embedding)


def deserialize_embedding(data: bytes) -> np.ndarray:
    """Deserialize bytes back to numpy array."""
    return pickle.loads(data)