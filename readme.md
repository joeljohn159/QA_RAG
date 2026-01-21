# QA_RAG - Question Answering with Retrieval-Augmented Generation

A production-ready question answering system that combines web scraping with vector-based retrieval and conversational AI. Built for indexing and querying fan pages, documentation, and FAQ content using Google's Gemini API and Chroma vector database.

## Features

- **Web FAQ Scraping**: Parse and index single-page FAQ content from any URL
- **Multi-source Support**: Combine documents (PDF, TXT) with web content
- **Persistent Vector Storage**: Chroma DB for efficient semantic search
- **Conversation Memory**: Context-aware responses that remember chat history
- **Incremental Indexing**: Add new documents without rebuilding the entire index
- **Source Attribution**: Track and display original sources for each answer
- **Production Ready**: Error handling, logging, and graceful fallbacks

## Prerequisites

- Python 3.8+
- Google Gemini API key (free tier available)
- pip package manager

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/joeljohn159/QA_RAG.git
cd QA_RAG
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your-gemini-api-key-here
```

**Getting your API key:**
1. Visit https://makersuite.google.com/app/apikey
2. Click "Create API Key"
3. Copy and paste into `.env`

### 5. Verify Installation

```bash
python main.py
```

## Usage

### Interactive Mode

```bash
python main.py
```

The system will prompt you for:

1. **File paths** (optional): Local documents to index
   ```
   docs/faq.txt, docs/guide.pdf
   ```

2. **Web URLs** (optional): FAQ pages to scrape
   ```
   https://example-fanpage.com/faq
   ```

### Example Session

```
🤔 Question: What are the system requirements?
💡 Answer: Based on the documentation...

Show sources? (y/n): y

📚 Sources:
1. Source: https://example-fanpage.com/faq
   The system requirements section states...

Commands:
- add      Add more documents later
- clear    Clear conversation history
- quit     Exit the application
```

## Commands

| Command | Action |
|---------|--------|
| `quit`  | Exit the application |
| `clear` | Clear conversation history |
| `add`   | Add more documents/URLs without restarting |

## Project Structure

```
QA_RAG/
├── main.py                 # Main application entry point
├── requirements.txt        # Python dependencies
├── .env                    # API keys (not committed)
├── .gitignore             # Git ignore rules
├── chroma_db/             # Vector database (persistent storage)
│   └── (auto-generated)
├── docs/                  # Sample documents directory
│   └── sample.txt
└── README.md              # This file
```

## Architecture

### Vector Storage
The system uses Chroma DB for semantic vector storage, enabling fast similarity-based retrieval. Collections are named by project, allowing multiple independent indexes.

### Retrieval Chain
- **Embeddings**: Google's Generative AI embeddings model
- **Retriever**: FAISS-style similarity search with configurable k=5 results
- **LLM**: Gemini 1.5 Flash for response generation
- **Memory**: Conversation buffer for context retention

### Web Scraping
Single-page HTML parsing with automatic cleanup:
- Removes script and style tags
- Extracts meaningful text content
- Preserves source metadata
- Handles timeouts and errors gracefully

## Configuration

### Adjusting Search Results

Edit in `main.py`:
```python
retriever=self.vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}  # Number of relevant chunks to retrieve
)
```

### Chunk Size and Overlap

Edit in `create_vectorstore()`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Size of each text chunk
    chunk_overlap=200     # Overlap between chunks
)
```

### Model Temperature

Edit in `__init__()`:
```python
self.llm = GoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7  # 0 = deterministic, 1 = creative
)
```

## Performance Considerations

- **First run**: Web scraping and vectorization may take 30-60 seconds depending on content size
- **Subsequent runs**: Load existing Chroma collection (< 1 second)
- **Query time**: 2-5 seconds per question
- **Memory usage**: Scales with number of documents (typically < 500MB for 100+ documents)

## Troubleshooting

### API Key Error
```
Error: GOOGLE_API_KEY not found
```
- Verify `.env` file exists in project root
- Check API key is valid at https://makersuite.google.com/app/apikey

### File Not Found
```
⚠️ File not found: docs/file.txt
```
- Verify file path is correct
- Use relative paths from project root

### Network Issues
```
Error loading FAQ from https://...
```
- Check internet connection
- Verify URL is accessible
- Some sites may block scraping (check robots.txt)

### Chroma DB Issues
Delete the `chroma_db/` directory to reset:
```bash
rm -rf chroma_db/  # macOS/Linux
rmdir /s chroma_db # Windows
```

## Dependencies Overview

| Package | Version | Purpose |
|---------|---------|---------|
| langchain | 0.1.0 | Core framework |
| langchain-google-genai | 0.0.6 | Gemini API integration |
| langchain-chroma | 0.1.0 | Vector store binding |
| chromadb | 0.4.24 | Vector database |
| beautifulsoup4 | 4.12.2 | HTML parsing |
| requests | 2.31.0 | HTTP requests |
| python-dotenv | 1.0.0 | Environment variables |

## Limitations & Future Work

**Current Limitations:**
- Single-page scraping only (no recursive crawling)
- In-memory conversation history (cleared on restart)
- No user authentication or multi-user support

**Planned Features:**
- Database persistence for conversation history
- Web UI (Streamlit/FastAPI)
- Batch processing for large document sets
- Custom RAG evaluation metrics
- API endpoint deployment

## Contributing

Contributions welcome. Please ensure:
- Code follows existing style
- Tests pass locally
- Clear commit messages
- Updated documentation

## License

MIT License - See LICENSE file for details

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review error messages in console output
3. Open an issue on GitHub with:
   - Error message (full traceback)
   - Steps to reproduce
   - Python/OS version
   - Contents of `.env` (without API key)

## Author

Built and maintained by the development team.

---

**Last Updated**: January 2026
**Status**: Active Development