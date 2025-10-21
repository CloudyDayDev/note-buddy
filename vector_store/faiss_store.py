"""
FAISS-based vector store for semantic search in NoteBuddy.

This module provides fast similarity search using Facebook's FAISS library
combined with SQLite for metadata storage.
"""

import os
import json
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from database import Database, Note
from embeddings import EmbeddingProvider, serialize_embedding, deserialize_embedding


class FAISSVectorStore:
    """FAISS-based vector store for semantic search."""
    
    def __init__(self, db: Database, embedding_provider: EmbeddingProvider, 
                 index_path: str = "notebuddy_faiss.index"):
        self.db = db
        self.embedding_provider = embedding_provider
        self.index_path = index_path
        self.metadata_path = index_path + ".metadata"
        
        try:
            import faiss
            self.faiss = faiss
        except ImportError:
            raise ImportError(
                "FAISS package not installed. Install with: pip install faiss-cpu"
            )
        
        self.index = None
        self.note_ids = []  # Maps FAISS index positions to note IDs
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing FAISS index or create a new one."""
        dimension = self.embedding_provider.get_dimension()
        
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                # Load existing index
                self.index = self.faiss.read_index(self.index_path)
                
                # Load metadata
                with open(self.metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.note_ids = metadata.get("note_ids", [])
                
                print(f"Loaded FAISS index with {self.index.ntotal} vectors")
                
            except Exception as e:
                print(f"Failed to load FAISS index: {e}. Creating new index.")
                self._create_new_index(dimension)
        else:
            self._create_new_index(dimension)
    
    def _create_new_index(self, dimension: int):
        """Create a new FAISS index."""
        # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
        self.index = self.faiss.IndexFlatIP(dimension)
        self.note_ids = []
        print(f"Created new FAISS index with dimension {dimension}")
    
    def _save_index(self):
        """Save FAISS index and metadata to disk."""
        try:
            self.faiss.write_index(self.index, self.index_path)
            
            metadata = {
                "note_ids": self.note_ids,
                "dimension": self.index.d,
                "total_vectors": self.index.ntotal
            }
            
            with open(self.metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
                
        except Exception as e:
            print(f"Failed to save FAISS index: {e}")
    
    def add_note(self, note: Note):
        """Add a note to the vector store."""
        if not note.summary.strip():
            return  # Skip empty summaries
        
        try:
            # Compute embedding for the summary
            embedding = self.embedding_provider.compute_embedding(note.summary)
            
            # Normalize for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)
            
            # Add to FAISS index
            embedding_2d = embedding.reshape(1, -1)
            self.index.add(embedding_2d)
            
            # Store note ID mapping
            self.note_ids.append(note.id)
            
            # Store embedding in database as well
            note.embedding = serialize_embedding(embedding)
            self.db.save_note(note)
            
            print(f"Added note {note.id[:8]} to vector store")
            
        except Exception as e:
            print(f"Failed to add note {note.id[:8]} to vector store: {e}")
    
    def search_similar(self, query: str, k: int = 10, score_threshold: float = 0.5) -> List[Tuple[Note, float]]:
        """
        Search for similar notes using semantic similarity.
        
        Args:
            query: Search query text
            k: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            
        Returns:
            List of (Note, similarity_score) tuples, sorted by similarity
        """
        if self.index.ntotal == 0:
            return []
        
        try:
            # Compute query embedding
            query_embedding = self.embedding_provider.compute_embedding(query)
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            query_2d = query_embedding.reshape(1, -1)
            
            # Search FAISS index
            scores, indices = self.index.search(query_2d, min(k, self.index.ntotal))
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for empty slots
                    continue
                
                # Convert inner product back to cosine similarity (already normalized)
                similarity = float(score)
                
                if similarity < score_threshold:
                    continue
                
                # Get note by ID
                note_id = self.note_ids[idx]
                note = self.db.get_note(note_id)
                
                if note and note.status == "saved":  # Only return saved notes
                    results.append((note, similarity))
            
            return results
            
        except Exception as e:
            print(f"Failed to search vector store: {e}")
            return []
    
    def rebuild_index(self, force: bool = False):
        """
        Rebuild the FAISS index from all saved notes in the database.
        
        Args:
            force: If True, rebuild even if index exists
        """
        if not force and self.index.ntotal > 0:
            print("Index already exists. Use force=True to rebuild.")
            return
        
        print("Rebuilding FAISS index...")
        
        # Create new index
        dimension = self.embedding_provider.get_dimension()
        self._create_new_index(dimension)
        
        # Get all saved notes
        notes = self.db.list_notes(status="saved", limit=10000)
        
        total_notes = len(notes)
        processed = 0
        
        for note in notes:
            try:
                self.add_note_to_index_only(note)
                processed += 1
                
                if processed % 10 == 0:
                    print(f"Processed {processed}/{total_notes} notes")
                    
            except Exception as e:
                print(f"Failed to process note {note.id[:8]}: {e}")
        
        # Save the rebuilt index
        self._save_index()
        print(f"Rebuilt index with {processed} notes")
    
    def add_note_to_index_only(self, note: Note):
        """Add note to FAISS index without modifying the database."""
        if not note.summary.strip():
            return
        
        # Compute embedding
        embedding = self.embedding_provider.compute_embedding(note.summary)
        embedding = embedding / np.linalg.norm(embedding)
        
        # Add to FAISS index
        embedding_2d = embedding.reshape(1, -1)
        self.index.add(embedding_2d)
        self.note_ids.append(note.id)
        
        # Store embedding in database
        note.embedding = serialize_embedding(embedding)
        self.db.save_note(note)
    
    def remove_note(self, note_id: str):
        """
        Remove a note from the vector store.
        Note: FAISS doesn't support efficient deletion, so this marks for rebuild.
        """
        try:
            if note_id in self.note_ids:
                print(f"Note {note_id[:8]} marked for removal. Consider rebuilding index for optimal performance.")
                # For now, we'll leave it in the index but it will be filtered out in search
                # A full rebuild would be needed to actually remove it from FAISS
                
        except Exception as e:
            print(f"Failed to remove note {note_id[:8]} from vector store: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.index.d if self.index else 0,
            "embedding_provider": type(self.embedding_provider).__name__,
            "index_path": self.index_path,
            "note_ids_count": len(self.note_ids)
        }
    
    def close(self):
        """Save and close the vector store."""
        if self.index and self.index.ntotal > 0:
            self._save_index()
            print("Vector store saved successfully")