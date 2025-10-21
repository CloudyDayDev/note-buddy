"""
Semantic search manager for NoteBuddy.

This module provides a unified interface for semantic search that combines
vector similarity search with fallback keyword search.
"""

from typing import List, Tuple, Optional, Union
from database import Database, Note
from embeddings import get_default_embedding_provider, EmbeddingProvider
from vector_store.faiss_store import FAISSVectorStore


class SemanticSearchManager:
    """
    Manages semantic search functionality with fallback to keyword search.
    """
    
    def __init__(self, db: Database, embedding_provider: Optional[EmbeddingProvider] = None):
        self.db = db
        self.embedding_provider = embedding_provider or get_default_embedding_provider()
        self.vector_store = None
        
        # Initialize vector store if embedding provider is available
        if self.embedding_provider:
            try:
                self.vector_store = FAISSVectorStore(self.db, self.embedding_provider)
                print(f"Semantic search enabled using {type(self.embedding_provider).__name__}")
            except Exception as e:
                print(f"Failed to initialize vector store: {e}")
                print("Falling back to keyword search only")
                self.vector_store = None
        else:
            print("No embedding provider available. Using keyword search only.")
    
    def search(self, query: str, limit: int = 10, semantic_weight: float = 0.7) -> List[Tuple[Note, float, str]]:
        """
        Search notes using hybrid semantic + keyword search.
        
        Args:
            query: Search query
            limit: Maximum number of results
            semantic_weight: Weight for semantic search (0.0 = keyword only, 1.0 = semantic only)
            
        Returns:
            List of (Note, score, search_type) tuples
        """
        if not self.vector_store or semantic_weight == 0.0:
            # Pure keyword search
            return self._keyword_search(query, limit)
        
        if semantic_weight == 1.0:
            # Pure semantic search
            return self._semantic_search(query, limit)
        
        # Hybrid search
        return self._hybrid_search(query, limit, semantic_weight)
    
    def _semantic_search(self, query: str, limit: int) -> List[Tuple[Note, float, str]]:
        """Perform semantic similarity search."""
        if not self.vector_store:
            return []
        
        try:
            results = self.vector_store.search_similar(query, k=limit, score_threshold=0.1)
            return [(note, score, "semantic") for note, score in results]
        except Exception as e:
            print(f"Semantic search failed: {e}")
            return self._keyword_search(query, limit)
    
    def _keyword_search(self, query: str, limit: int) -> List[Tuple[Note, float, str]]:
        """Perform keyword-based search."""
        results = self.db.search_notes(query)[:limit]
        
        # Assign scores based on query match quality
        scored_results = []
        query_lower = query.lower()
        
        for note in results:
            score = self._calculate_keyword_score(note, query_lower)
            scored_results.append((note, score, "keyword"))
        
        # Sort by score descending
        scored_results.sort(key=lambda x: x[1], reverse=True)
        return scored_results
    
    def _calculate_keyword_score(self, note: Note, query_lower: str) -> float:
        """Calculate relevance score for keyword search."""
        score = 0.0
        
        # Check summary (highest weight)
        if query_lower in note.summary.lower():
            score += 0.6
            # Bonus for exact phrase match
            if query_lower in note.summary.lower():
                score += 0.2
        
        # Check tags (medium weight)
        if note.tags and query_lower in note.tags.lower():
            score += 0.3
        
        # Check original content (lower weight)
        if query_lower in note.original.lower():
            score += 0.2
        
        # Normalize score to 0-1 range
        return min(score, 1.0)
    
    def _hybrid_search(self, query: str, limit: int, semantic_weight: float) -> List[Tuple[Note, float, str]]:
        """Combine semantic and keyword search results."""
        # Get semantic results
        semantic_results = self._semantic_search(query, limit * 2)  # Get more for merging
        
        # Get keyword results  
        keyword_results = self._keyword_search(query, limit * 2)
        
        # Combine and re-score
        combined_results = {}
        
        # Add semantic results
        for note, score, _ in semantic_results:
            combined_score = score * semantic_weight
            combined_results[note.id] = (note, combined_score, "hybrid")
        
        # Add keyword results
        keyword_weight = 1.0 - semantic_weight
        for note, score, _ in keyword_results:
            if note.id in combined_results:
                # Combine scores
                existing_note, existing_score, _ = combined_results[note.id]
                new_score = existing_score + (score * keyword_weight)
                combined_results[note.id] = (existing_note, new_score, "hybrid")
            else:
                # Add new result
                combined_results[note.id] = (note, score * keyword_weight, "hybrid")
        
        # Sort by combined score and return top results
        final_results = list(combined_results.values())
        final_results.sort(key=lambda x: x[1], reverse=True)
        
        return final_results[:limit]
    
    def add_note_to_index(self, note: Note):
        """Add a note to the semantic search index."""
        if self.vector_store and note.status == "saved":
            try:
                self.vector_store.add_note(note)
            except Exception as e:
                print(f"Failed to add note to search index: {e}")
    
    def rebuild_index(self, force: bool = False):
        """Rebuild the semantic search index."""
        if self.vector_store:
            try:
                self.vector_store.rebuild_index(force=force)
                return True
            except Exception as e:
                print(f"Failed to rebuild search index: {e}")
                return False
        else:
            print("No vector store available for indexing")
            return False
    
    def get_search_stats(self) -> dict:
        """Get search system statistics."""
        stats = {
            "embedding_provider": type(self.embedding_provider).__name__ if self.embedding_provider else None,
            "vector_store_available": self.vector_store is not None,
            "total_notes": len(self.db.list_notes(status="saved", limit=10000))
        }
        
        if self.vector_store:
            stats.update(self.vector_store.get_stats())
        
        return stats
    
    def close(self):
        """Clean up resources."""
        if self.vector_store:
            self.vector_store.close()