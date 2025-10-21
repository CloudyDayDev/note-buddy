# NoteBuddy Usage Guide

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Basic Usage

#### Create a summary from a conversation
```bash
# From a file
python main.py prepare-save --file examples/detailed_conversation.txt --url "https://meeting.example.com/123"

# From text directly
python main.py prepare-save --text "User: How do we deploy? Assistant: Use Docker and Kubernetes..."

# From stdin (pipe)
cat conversation.txt | python main.py prepare-save
```

#### Review and save the draft
```bash
# List current drafts
python main.py list-notes --status=draft

# Optionally rewrite the draft
python main.py rewrite "make it more concise and professional"

# Save the draft with additional tags
python main.py save --tags "deployment,kubernetes,meeting"
```

#### Search your notes
```bash
# Basic search (uses best available method)
python main.py search "kubernetes deployment"

# Force semantic search (if available)
python main.py search "kubernetes deployment" --mode=semantic

# Force keyword search only
python main.py search "kubernetes deployment" --mode=keyword

# Hybrid search (combines both)
python main.py search "kubernetes deployment" --mode=hybrid --verbose
```

## Semantic Search Setup

### Option 1: OpenAI Embeddings (Recommended)
1. Get an OpenAI API key from https://platform.openai.com/
2. Set environment variable:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
3. Rebuild the search index:
   ```bash
   python main.py index-rebuild
   ```

### Option 2: Local Embeddings (No API key needed)
1. Install additional packages:
   ```bash
   pip install sentence-transformers
   ```
2. Rebuild the search index:
   ```bash
   python main.py index-rebuild
   ```

## Advanced Features

### Index Management
```bash
# Check search system status
python main.py index-stats

# Rebuild search index (do this after changing embedding providers)
python main.py index-rebuild --force

# Rebuild with verbose output
python main.py index-rebuild --verbose
```

### Search Modes Explained

- **auto**: Automatically chooses the best available search method
- **semantic**: Uses vector similarity search for meaning-based matching
- **keyword**: Traditional text-based search (always available)
- **hybrid**: Combines semantic and keyword search for best results

### Configuration

#### Environment Variables
```bash
# OpenAI configuration
export OPENAI_API_KEY="your-key"

# Database location (optional)
export DATABASE_PATH="./my_notes.db"

# Enable verbose logging
export VERBOSE=true
```

#### .env File
Copy `.env.example` to `.env` and fill in your configuration:
```bash
cp .env.example .env
# Edit .env with your settings
```

## Examples

### Example 1: Meeting Notes
```bash
# Create summary from meeting transcript
python main.py prepare-save --file meeting_transcript.txt --url "https://zoom.us/rec/123"

# Review the generated summary
python main.py list-notes --status=draft

# Save with meeting tags
python main.py save --tags "team-meeting,sprint-planning,q4-goals"
```

### Example 2: Research Notes
```bash
# Process research conversation
echo "User: What are the latest trends in AI? Assistant: Current trends include..." | \
python main.py prepare-save --url "https://chat.openai.com/session/456"

# Rewrite for academic style
python main.py rewrite "make it more academic and include key citations"

# Save with research tags
python main.py save --tags "ai-research,trends,academic"
```

### Example 3: Finding Related Notes
```bash
# Search using semantic similarity
python main.py search "machine learning deployment" --mode=semantic --verbose

# Search with high result limit
python main.py search "kubernetes" --limit=20

# View specific note
python main.py show a1b2c3d4  # Use partial note ID
```

## Troubleshooting

### Common Issues

#### "No embedding provider available"
- Install sentence-transformers: `pip install sentence-transformers`
- Or set OpenAI API key: `export OPENAI_API_KEY="your-key"`

#### "Failed to load FAISS index"
- Rebuild the index: `python main.py index-rebuild --force`
- Check that faiss-cpu is installed: `pip install faiss-cpu`

#### Poor search results
- Try different search modes: `--mode=hybrid`
- Rebuild index after adding many notes: `python main.py index-rebuild`
- Use more specific search terms

#### Performance issues
- Limit search results: `--limit=5`
- Use keyword search for faster results: `--mode=keyword`
- Check index stats: `python main.py index-stats`

### Getting Help
```bash
# Help for any command
python main.py --help
python main.py search --help
python main.py prepare-save --help
```

## Best Practices

1. **Use descriptive URLs** when saving conversations for better tracking
2. **Add relevant tags** to improve searchability
3. **Rebuild the index** after adding many notes or changing providers
4. **Use semantic search** for concept-based queries, keyword search for exact terms
5. **Review drafts** before saving to ensure quality summaries
6. **Keep conversations focused** for better summary extraction

## Integration Tips

### Shell Aliases
Add to your `.bashrc` or `.zshrc`:
```bash
alias nb="python /path/to/notebuddy/main.py"
alias nbs="python /path/to/notebuddy/main.py search"
alias nbsave="python /path/to/notebuddy/main.py prepare-save"
```

### Workflow Integration
```bash
# Process clipboard content
pbpaste | python main.py prepare-save

# Save meeting notes with timestamp
python main.py prepare-save --file meeting.txt --url "$(date '+%Y-%m-%d')-team-meeting"
```