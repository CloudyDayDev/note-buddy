import pytest
import tempfile
import os
from database import Database, Note


class TestDatabase:
    """Test cases for database operations."""
    
    def setup_method(self):
        """Create a temporary database for each test."""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.db = Database(self.temp_db.name)
    
    def teardown_method(self):
        """Clean up temporary database after each test."""
        os.unlink(self.temp_db.name)
    
    def test_init_db(self):
        """Test database initialization."""
        # Database should be created without errors
        assert os.path.exists(self.temp_db.name)
        
        # Should be able to create another instance
        db2 = Database(self.temp_db.name)
        assert db2.db_path == self.temp_db.name
    
    def test_save_and_get_note(self):
        """Test saving and retrieving notes."""
        note = Note(
            summary="Test summary",
            original="Test conversation",
            tags="test,demo",
            status="draft"
        )
        
        # Save note
        note_id = self.db.save_note(note)
        assert note_id == note.id
        
        # Retrieve note
        retrieved_note = self.db.get_note(note_id)
        assert retrieved_note is not None
        assert retrieved_note.summary == "Test summary"
        assert retrieved_note.original == "Test conversation"
        assert retrieved_note.tags == "test,demo"
        assert retrieved_note.status == "draft"
    
    def test_get_nonexistent_note(self):
        """Test retrieving a note that doesn't exist."""
        result = self.db.get_note("nonexistent-id")
        assert result is None
    
    def test_get_draft_note(self):
        """Test retrieving draft notes."""
        # No draft initially
        assert self.db.get_draft_note() is None
        
        # Create a draft note
        draft_note = Note(summary="Draft", original="Draft conv", status="draft")
        self.db.save_note(draft_note)
        
        # Should retrieve the draft
        retrieved_draft = self.db.get_draft_note()
        assert retrieved_draft is not None
        assert retrieved_draft.id == draft_note.id
        assert retrieved_draft.status == "draft"
        
        # Create a saved note (shouldn't affect draft retrieval)
        saved_note = Note(summary="Saved", original="Saved conv", status="saved")
        self.db.save_note(saved_note)
        
        # Should still get the same draft
        retrieved_draft2 = self.db.get_draft_note()
        assert retrieved_draft2.id == draft_note.id
    
    def test_search_notes(self):
        """Test searching notes."""
        # Create test notes
        note1 = Note(summary="Meeting with team", original="Discussed project timeline", 
                    tags="meeting,project", status="saved")
        note2 = Note(summary="Code review", original="Reviewed pull requests", 
                    tags="code,review", status="saved")
        note3 = Note(summary="Project planning", original="Planning next sprint", 
                    tags="planning,project", status="saved")
        
        self.db.save_note(note1)
        self.db.save_note(note2)
        self.db.save_note(note3)
        
        # Search by summary
        results = self.db.search_notes("meeting")
        assert len(results) == 1
        assert results[0].id == note1.id
        
        # Search by tags
        results = self.db.search_notes("project")
        assert len(results) == 2
        note_ids = {note.id for note in results}
        assert note1.id in note_ids
        assert note3.id in note_ids
        
        # Search by original content
        results = self.db.search_notes("pull requests")
        assert len(results) == 1
        assert results[0].id == note2.id
        
        # Search with no matches
        results = self.db.search_notes("nonexistent")
        assert len(results) == 0
    
    def test_list_notes(self):
        """Test listing notes by status."""
        # Create notes with different statuses
        draft1 = Note(summary="Draft 1", original="Draft content 1", status="draft")
        draft2 = Note(summary="Draft 2", original="Draft content 2", status="draft")
        saved1 = Note(summary="Saved 1", original="Saved content 1", status="saved")
        saved2 = Note(summary="Saved 2", original="Saved content 2", status="saved")
        
        self.db.save_note(draft1)
        self.db.save_note(draft2)
        self.db.save_note(saved1)
        self.db.save_note(saved2)
        
        # List drafts
        drafts = self.db.list_notes(status="draft")
        assert len(drafts) == 2
        draft_ids = {note.id for note in drafts}
        assert draft1.id in draft_ids
        assert draft2.id in draft_ids
        
        # List saved notes
        saved = self.db.list_notes(status="saved")
        assert len(saved) == 2
        saved_ids = {note.id for note in saved}
        assert saved1.id in saved_ids
        assert saved2.id in saved_ids
        
        # Test limit
        saved_limited = self.db.list_notes(status="saved", limit=1)
        assert len(saved_limited) == 1
    
    def test_delete_note(self):
        """Test deleting notes."""
        note = Note(summary="To be deleted", original="Delete me", status="saved")
        note_id = self.db.save_note(note)
        
        # Note should exist
        assert self.db.get_note(note_id) is not None
        
        # Delete note
        result = self.db.delete_note(note_id)
        assert result is True
        
        # Note should no longer exist
        assert self.db.get_note(note_id) is None
        
        # Deleting non-existent note should return False
        result = self.db.delete_note("nonexistent")
        assert result is False
    
    def test_update_note_status(self):
        """Test updating note status."""
        note = Note(summary="Test", original="Test", status="draft")
        note_id = self.db.save_note(note)
        
        # Update status
        result = self.db.update_note_status(note_id, "saved")
        assert result is True
        
        # Verify status was updated
        updated_note = self.db.get_note(note_id)
        assert updated_note.status == "saved"
        
        # Updating non-existent note should return False
        result = self.db.update_note_status("nonexistent", "saved")
        assert result is False


class TestNote:
    """Test cases for Note class."""
    
    def test_note_creation(self):
        """Test creating a note with default values."""
        note = Note()
        
        assert note.id is not None
        assert len(note.id) > 0  # Should generate UUID
        assert note.summary == ""
        assert note.original == ""
        assert note.tags == ""
        assert note.status == "draft"
        assert note.source_url == ""
        assert note.embedding is None
        assert note.created_at is not None
    
    def test_note_creation_with_values(self):
        """Test creating a note with specific values."""
        note = Note(
            id="test-id",
            summary="Test summary",
            original="Test original",
            tags="test,note",
            status="saved",
            source_url="https://example.com",
            created_at="2023-01-01T00:00:00"
        )
        
        assert note.id == "test-id"
        assert note.summary == "Test summary"
        assert note.original == "Test original"
        assert note.tags == "test,note"
        assert note.status == "saved"
        assert note.source_url == "https://example.com"
        assert note.created_at == "2023-01-01T00:00:00"
    
    def test_note_to_dict(self):
        """Test converting note to dictionary."""
        note = Note(
            summary="Test",
            original="Original",
            tags="tag1,tag2",
            status="saved"
        )
        
        note_dict = note.to_dict()
        
        assert note_dict['id'] == note.id
        assert note_dict['summary'] == "Test"
        assert note_dict['original'] == "Original"
        assert note_dict['tags'] == "tag1,tag2"
        assert note_dict['status'] == "saved"
        assert note_dict['source_url'] == ""
        assert note_dict['embedding'] is None
        assert note_dict['created_at'] == note.created_at