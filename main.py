#!/usr/bin/env python3
"""
NoteBuddy - Your chatty little note friend.

A CLI tool for capturing conversations and extracting important information
using LLM-based summarization.
"""

import sys
import os
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
import json

from database import Database, Note
from ai.openai_provider import generate_summary_from_conversation, OpenAIProvider
from semantic_search import SemanticSearchManager

# Initialize rich console for pretty output
console = Console()

# Initialize typer app
app = typer.Typer(
    name="notebuddy",
    help="NoteBuddy - Your chatty little note friend for conversation summaries.",
    no_args_is_help=True
)

# Global database instance
db = Database()

# Global semantic search manager (initialized lazily)
search_manager = None


def get_search_manager() -> SemanticSearchManager:
    """Get or initialize the semantic search manager."""
    global search_manager
    if search_manager is None:
        search_manager = SemanticSearchManager(db)
    return search_manager


@app.command()
def prepare_save(
    text: Optional[str] = typer.Option(None, "--text", "-t", help="Conversation text directly"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="Path to conversation file"),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Source URL of the conversation"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose output")
):
    """
    Prepare a conversation summary and save as draft.
    
    You can provide conversation content via:
    - --text "conversation content"
    - --file path/to/conversation.txt
    - stdin (pipe content)
    """
    
    # Get conversation content from various sources
    conversation = ""
    
    if text:
        conversation = text
    elif file:
        if not os.path.exists(file):
            console.print(f"[red]Error: File not found: {file}[/red]")
            raise typer.Exit(1)
        
        try:
            with open(file, 'r', encoding='utf-8') as f:
                conversation = f.read()
        except Exception as e:
            console.print(f"[red]Error reading file: {e}[/red]")
            raise typer.Exit(1)
    else:
        # Read from stdin
        if sys.stdin.isatty():
            console.print("[yellow]No input provided. Use --text, --file, or pipe content via stdin.[/yellow]")
            raise typer.Exit(1)
        
        conversation = sys.stdin.read()
    
    if not conversation.strip():
        console.print("[red]Error: No conversation content provided.[/red]")
        raise typer.Exit(1)
    
    if verbose:
        console.print(f"[dim]Processing conversation ({len(conversation)} characters)...[/dim]")
    
    # Generate summary using LLM
    try:
        with console.status("[bold green]Generating summary..."):
            summary_data = generate_summary_from_conversation(conversation, url or "")
        
        # Create summary text from extracted data
        summary_parts = []
        if summary_data.get("summary"):
            summary_parts.append(summary_data["summary"])
        
        if summary_data.get("action_items"):
            summary_parts.append("\nAction Items:")
            for item in summary_data["action_items"]:
                summary_parts.append(f"- {item}")
        
        if summary_data.get("decisions"):
            summary_parts.append("\nDecisions:")
            for decision in summary_data["decisions"]:
                summary_parts.append(f"- {decision}")
        
        if summary_data.get("references"):
            summary_parts.append("\nReferences:")
            for ref in summary_data["references"]:
                summary_parts.append(f"- {ref}")
        
        summary_text = "\n".join(summary_parts)
        tags = ",".join(summary_data.get("tags", []))
        
        # Save as draft
        note = Note(
            summary=summary_text,
            original=conversation,
            tags=tags,
            status="draft",
            source_url=url or ""
        )
        
        note_id = db.save_note(note)
        
        # Display the draft summary
        console.print("\n[bold green]✓ Draft summary generated![/bold green]")
        console.print(Panel(
            summary_text,
            title="Draft Summary",
            border_style="green"
        ))
        
        if tags:
            console.print(f"[dim]Suggested tags: {tags}[/dim]")
        
        console.print(f"\n[dim]Draft ID: {note_id}[/dim]")
        console.print("[yellow]Review the draft and use 'notebuddy save' to save it, or 'notebuddy rewrite' to modify it.[/yellow]")
        
    except Exception as e:
        console.print(f"[red]Error generating summary: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def rewrite(
    instruction: str = typer.Argument(..., help="How to rewrite the draft (e.g., 'make more concise')"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose output")
):
    """
    Rewrite the current draft summary with specific instructions.
    """
    
    # Get current draft
    draft = db.get_draft_note()
    if not draft:
        console.print("[red]No draft found. Use 'prepare-save' first to create a draft.[/red]")
        raise typer.Exit(1)
    
    if verbose:
        console.print(f"[dim]Rewriting draft with instruction: {instruction}[/dim]")
    
    try:
        # Use OpenAI to rewrite
        provider = OpenAIProvider()
        
        with console.status("[bold green]Rewriting summary..."):
            new_summary = provider.rewrite_summary(draft.summary, instruction)
        
        # Update the draft
        draft.summary = new_summary
        db.save_note(draft)
        
        console.print("\n[bold green]✓ Draft rewritten![/bold green]")
        console.print(Panel(
            new_summary,
            title="Rewritten Draft",
            border_style="green"
        ))
        
    except Exception as e:
        console.print(f"[red]Error rewriting summary: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def save(
    tags: Optional[str] = typer.Option(None, "--tags", "-t", help="Additional tags (comma-separated)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose output")
):
    """
    Save the current draft as a final note.
    """
    
    # Get current draft
    draft = db.get_draft_note()
    if not draft:
        console.print("[red]No draft found. Use 'prepare-save' first to create a draft.[/red]")
        raise typer.Exit(1)
    
    # Update tags if provided
    if tags:
        existing_tags = draft.tags.split(",") if draft.tags else []
        new_tags = [tag.strip() for tag in tags.split(",")]
        all_tags = list(set(existing_tags + new_tags))  # Remove duplicates
        draft.tags = ",".join(filter(None, all_tags))
    
    # Update status to saved
    draft.status = "saved"
    db.save_note(draft)
    
    # Add to semantic search index
    try:
        search_mgr = get_search_manager()
        search_mgr.add_note_to_index(draft)
    except Exception as e:
        if verbose:
            console.print(f"[dim]Note: Failed to add to search index: {e}[/dim]")
    
    console.print(f"[bold green]✓ Note saved![/bold green]")
    console.print(f"[dim]Note ID: {draft.id}[/dim]")
    
    if draft.tags:
        console.print(f"[dim]Tags: {draft.tags}[/dim]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum number of results"),
    mode: str = typer.Option("auto", "--mode", "-m", help="Search mode: auto, semantic, keyword, hybrid"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show full content and search details")
):
    """
    Search saved notes by content or tags using semantic similarity and/or keyword matching.
    
    Search modes:
    - auto: Choose best available method (semantic if available, otherwise keyword)
    - semantic: Use only semantic similarity search
    - keyword: Use only keyword-based search
    - hybrid: Combine semantic and keyword search
    """
    
    search_mgr = get_search_manager()
    
    # Determine search parameters based on mode
    if mode == "semantic":
        semantic_weight = 1.0
    elif mode == "keyword":
        semantic_weight = 0.0
    elif mode == "hybrid":
        semantic_weight = 0.7
    else:  # auto
        # Use semantic if available, otherwise keyword
        semantic_weight = 1.0 if search_mgr.vector_store else 0.0
    
    if verbose:
        stats = search_mgr.get_search_stats()
        console.print(f"[dim]Search mode: {mode}, Provider: {stats.get('embedding_provider', 'None')}[/dim]")
    
    # Perform search
    try:
        results = search_mgr.search(query, limit=limit, semantic_weight=semantic_weight)
    except Exception as e:
        console.print(f"[red]Search failed: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)
    
    if not results:
        console.print(f"[yellow]No notes found matching '{query}'[/yellow]")
        return
    
    # Display results
    search_type = results[0][2] if results else "unknown"
    console.print(f"[bold green]Found {len(results)} notes matching '{query}' ({search_type} search):[/bold green]\n")
    
    for i, (note, score, search_type) in enumerate(results, 1):
        # Create a table for each note
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="dim")
        table.add_column("Value")
        
        table.add_row("ID", note.id[:8] + "...")
        table.add_row("Created", note.created_at[:19])
        
        if verbose:
            table.add_row("Score", f"{score:.3f}")
            table.add_row("Type", search_type)
        
        if note.tags:
            table.add_row("Tags", note.tags)
        
        if note.source_url:
            table.add_row("Source", note.source_url)
        
        # Show summary (truncated unless verbose)
        summary_text = note.summary
        if not verbose and len(summary_text) > 200:
            summary_text = summary_text[:200] + "..."
        
        console.print(f"[bold]{i}. Note {note.id[:8]}[/bold]")
        console.print(table)
        console.print(Panel(summary_text, border_style="dim"))
        console.print()


@app.command()
def list_notes(
    status: str = typer.Option("saved", "--status", "-s", help="Filter by status (draft/saved)"),
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum number of results")
):
    """
    List notes by status.
    """
    
    notes = db.list_notes(status=status, limit=limit)
    
    if not notes:
        console.print(f"[yellow]No {status} notes found.[/yellow]")
        return
    
    console.print(f"[bold green]{len(notes)} {status} notes:[/bold green]\n")
    
    table = Table()
    table.add_column("ID", style="dim")
    table.add_column("Created", style="dim")
    table.add_column("Tags", style="blue")
    table.add_column("Summary Preview", style="white")
    
    for note in notes:
        preview = note.summary[:100] + "..." if len(note.summary) > 100 else note.summary
        preview = preview.replace("\n", " ")
        
        table.add_row(
            note.id[:8],
            note.created_at[:19],
            note.tags or "-",
            preview
        )
    
    console.print(table)


@app.command()
def show(
    note_id: str = typer.Argument(..., help="Note ID (full or partial)")
):
    """
    Show a specific note by ID.
    """
    
    # Try to find note by full or partial ID
    note = db.get_note(note_id)
    if not note:
        # Search by partial ID
        all_notes = db.list_notes(status="saved", limit=1000) + db.list_notes(status="draft", limit=1000)
        matching_notes = [n for n in all_notes if n.id.startswith(note_id)]
        
        if not matching_notes:
            console.print(f"[red]Note not found: {note_id}[/red]")
            raise typer.Exit(1)
        elif len(matching_notes) > 1:
            console.print(f"[yellow]Multiple notes match '{note_id}'. Please be more specific:[/yellow]")
            for note in matching_notes:
                console.print(f"  {note.id[:8]} - {note.created_at[:19]}")
            raise typer.Exit(1)
        else:
            note = matching_notes[0]
    
    # Display the note
    table = Table(show_header=False, box=None)
    table.add_column("Key", style="bold")
    table.add_column("Value")
    
    table.add_row("ID", note.id)
    table.add_row("Status", note.status)
    table.add_row("Created", note.created_at)
    table.add_row("Tags", note.tags or "None")
    
    if note.source_url:
        table.add_row("Source URL", note.source_url)
    
    console.print(table)
    console.print()
    
    console.print(Panel(
        note.summary,
        title="Summary",
        border_style="green"
    ))


@app.command()
def index_rebuild(
    force: bool = typer.Option(False, "--force", "-f", help="Force rebuild even if index exists"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed progress")
):
    """
    Rebuild the semantic search index from all saved notes.
    """
    
    search_mgr = get_search_manager()
    
    if not search_mgr.vector_store:
        console.print("[yellow]Semantic search not available. Install required packages or configure API keys.[/yellow]")
        console.print("Required: pip install faiss-cpu sentence-transformers")
        console.print("Or set OPENAI_API_KEY for OpenAI embeddings")
        return
    
    if verbose:
        stats = search_mgr.get_search_stats()
        console.print(f"[dim]Current index has {stats.get('total_vectors', 0)} vectors[/dim]")
    
    console.print("[bold blue]Rebuilding semantic search index...[/bold blue]")
    
    with console.status("[bold green]Processing notes..."):
        success = search_mgr.rebuild_index(force=force)
    
    if success:
        stats = search_mgr.get_search_stats()
        console.print(f"[bold green]✓ Index rebuilt successfully![/bold green]")
        console.print(f"[dim]Total vectors: {stats.get('total_vectors', 0)}[/dim]")
    else:
        console.print("[red]Failed to rebuild index. Check error messages above.[/red]")


@app.command()
def index_stats():
    """
    Show semantic search index statistics.
    """
    
    search_mgr = get_search_manager()
    stats = search_mgr.get_search_stats()
    
    table = Table(title="Search System Statistics")
    table.add_column("Property", style="bold")
    table.add_column("Value", style="green")
    
    table.add_row("Embedding Provider", stats.get('embedding_provider') or "None")
    table.add_row("Vector Store Available", "Yes" if stats.get('vector_store_available') else "No")
    table.add_row("Total Notes", str(stats.get('total_notes', 0)))
    
    if stats.get('vector_store_available'):
        table.add_row("Indexed Vectors", str(stats.get('total_vectors', 0)))
        table.add_row("Vector Dimension", str(stats.get('dimension', 0)))
        table.add_row("Index Path", stats.get('index_path', 'Unknown'))
    
    console.print(table)
    
    if not stats.get('vector_store_available'):
        console.print("\n[yellow]To enable semantic search:[/yellow]")
        console.print("1. Install packages: pip install faiss-cpu sentence-transformers")
        console.print("2. Or set OPENAI_API_KEY environment variable")
        console.print("3. Run: notebuddy index-rebuild")


if __name__ == "__main__":
    try:
        app()
    finally:
        # Clean up resources
        if search_manager:
            search_manager.close()