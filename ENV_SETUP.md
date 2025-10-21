# Environment Setup for NoteBuddy

## Quick Start

### 1. Activate the Virtual Environment

**On macOS/Linux:**
```bash
source .venv/bin/activate
```

**On Windows:**
```bash
.venv\Scripts\activate
```

### 2. Verify Activation
When activated, your terminal prompt should show `(.venv)` at the beginning:
```bash
(.venv) user@computer note-buddy %
```

You can also verify by checking the Python path:
```bash
which python
# Should show: /path/to/note-buddy/.venv/bin/python
```

### 3. Run NoteBuddy
```bash
python main.py --help
```

### 4. Deactivate (when done)
```bash
deactivate
```

## One-Time Setup (Already Done)

If you need to recreate the environment:

### 1. Create Virtual Environment
```bash
python3 -m venv .venv
```

### 2. Activate Environment
```bash
source .venv/bin/activate  # macOS/Linux
# OR
.venv\Scripts\activate     # Windows
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Information

- **Environment Type**: Virtual Environment
- **Python Version**: 3.13.7
- **Location**: `/Users/namfon.intharak/WorkSpace/AI/note-buddy/.venv/`

## Usage with NoteBuddy

Once the environment is activated, you can use all NoteBuddy commands:

```bash
# Check if semantic search is available
python main.py index-stats

# Test with sample conversation
python main.py prepare-save --file examples/detailed_conversation.txt

# Search your notes
python main.py search "meeting" --mode=auto
```

## Troubleshooting

### Environment Not Activated
If you see import errors, make sure the virtual environment is activated:
```bash
source .venv/bin/activate
which python  # Should point to .venv/bin/python
```

### Missing Packages
If packages are missing, reinstall them:
```bash
pip install -r requirements.txt
```

### Semantic Search Not Available
Install optional dependencies for full functionality:
```bash
pip install sentence-transformers  # For local embeddings
# OR set OpenAI API key for cloud embeddings
export OPENAI_API_KEY="your-api-key"
```

## Quick Commands

```bash
# Daily workflow
source .venv/bin/activate              # Activate environment
python main.py prepare-save --file conversation.txt
python main.py save --tags "meeting"
python main.py search "action items"  # Search your notes
deactivate                            # Deactivate when done
```