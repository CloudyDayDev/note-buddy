import sqlite3
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any
import os


class Note:
    """Data class representing a note/conversation summary."""
    
    def __init__(self, id: Optional[str] = None, summary: str = "", original: str = "", 
                 tags: str = "", status: str = "draft", source_url: str = "", 
                 embedding: Optional[bytes] = None, created_at: Optional[str] = None):
        self.id = id or str(uuid.uuid4())
        self.summary = summary
        self.original = original
        self.tags = tags
        self.status = status  # draft or saved
        self.source_url = source_url
        self.embedding = embedding
        self.created_at = created_at or datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert note to dictionary."""
        return {
            'id': self.id,
            'summary': self.summary,
            'original': self.original,
            'tags': self.tags,
            'status': self.status,
            'source_url': self.source_url,
            'embedding': self.embedding,
            'created_at': self.created_at
        }


class Database:
    """Database operations for NoteBuddy."""
    
    def __init__(self, db_path: str = "notebuddy.db"):
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """Initialize the database with required tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    original TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    status TEXT DEFAULT 'draft',
                    source_url TEXT DEFAULT '',
                    embedding BLOB,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()
    
    def save_note(self, note: Note) -> str:
        """Save a note to the database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO notes 
                (id, summary, original, tags, status, source_url, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                note.id, note.summary, note.original, note.tags, 
                note.status, note.source_url, note.embedding, note.created_at
            ))
            conn.commit()
        return note.id
    
    def get_note(self, note_id: str) -> Optional[Note]:
        """Retrieve a note by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,))
            row = cursor.fetchone()
            if row:
                return Note(*row)
        return None
    
    def get_draft_note(self) -> Optional[Note]:
        """Get the current draft note (there should only be one)."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM notes WHERE status = 'draft' ORDER BY created_at DESC LIMIT 1"
            )
            row = cursor.fetchone()
            if row:
                return Note(*row)
        return None
    
    def search_notes(self, query: str) -> List[Note]:
        """Search notes by text in summary, original, or tags."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM notes 
                WHERE status = 'saved' AND (
                    summary LIKE ? OR 
                    original LIKE ? OR 
                    tags LIKE ?
                )
                ORDER BY created_at DESC
            """, (f"%{query}%", f"%{query}%", f"%{query}%"))
            
            return [Note(*row) for row in cursor.fetchall()]
    
    def search_notes_semantic(self, query: str, limit: int = 10) -> List[Note]:
        """
        Search notes using semantic similarity.
        This method is used by the semantic search functionality.
        """
        # This will be called by the vector store, but we provide a fallback here
        return self.search_notes(query)[:limit]
    
    def list_notes(self, status: str = "saved", limit: int = 50) -> List[Note]:
        """List notes with optional status filter."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM notes WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit)
            )
            return [Note(*row) for row in cursor.fetchall()]
    
    def delete_note(self, note_id: str) -> bool:
        """Delete a note by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    def update_note_status(self, note_id: str, status: str) -> bool:
        """Update the status of a note."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE notes SET status = ? WHERE id = ?", 
                (status, note_id)
            )
            conn.commit()
            return cursor.rowcount > 0