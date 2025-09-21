# RAG System with PostgreSQL and OpenAI

A basic Retrieval-Augmented Generation (RAG) system built in Python that stores document embeddings in PostgreSQL and uses OpenAI's API for generating responses.

## Features

- **Document Processing**: Automatic text chunking and embedding generation
- **Vector Storage**: PostgreSQL with pgvector extension for efficient similarity search
- **OpenAI Integration**: Uses OpenAI's embedding and chat completion APIs
- **RAG Pipeline**: Combines retrieval and generation for accurate, context-aware responses
- **Flexible Configuration**: Environment-based configuration for easy deployment

## Prerequisites

1. **PostgreSQL** with pgvector extension
2. **Python 3.8+**
3. **OpenAI API Key**

## Installation

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up PostgreSQL with pgvector:
   ```bash
   # Install pgvector extension
   # On Ubuntu/Debian:
   sudo apt install postgresql-14-pgvector
   
   # On macOS with Homebrew:
   brew install pgvector
   ```

4. Create a PostgreSQL database:
   ```sql
   CREATE DATABASE rag_db;
   ```

5. Create environment file:
   ```bash
   cp env_template.txt .env
   # Edit .env with your configuration
   ```

## Configuration

Edit the `.env` file with your settings:

```env
# Database Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=rag_db
DB_USER=postgres
DB_PASSWORD=your_password_here

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-ada-002

# RAG Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVAL_DOCS=5
```

## Usage

### Basic Usage

```python
from rag_system import RAGSystem

# Initialize the system
rag = RAGSystem()

# Add documents
doc_id = rag.add_document(
    content="Your document content here...",
    metadata={"title": "Document Title", "author": "Author Name"}
)

# Query the system
result = rag.query("What is this document about?")
print(result['answer'])

# Close the system
rag.close()
```

### Running the Example

```bash
python example.py
```

The example script demonstrates:
- Adding sample documents to the knowledge base
- Querying the system with various questions
- Retrieving relevant documents
- Getting AI-generated answers

## API Reference

### RAGSystem

Main class for interacting with the RAG system.

#### Methods

- `add_document(content, metadata=None)`: Add a single document
- `add_documents(documents)`: Add multiple documents
- `query(question, max_docs=5, system_prompt=None)`: Query with natural language
- `search(query, limit=5)`: Search for relevant documents only
- `get_document(document_id)`: Retrieve a specific document
- `delete_document(document_id)`: Delete a document
- `get_stats()`: Get knowledge base statistics
- `close()`: Close database connections

## Architecture

The system consists of several key components:

1. **DatabaseManager**: Handles PostgreSQL connections and schema management
2. **DocumentProcessor**: Chunks text and generates embeddings
3. **VectorStore**: Manages document storage and similarity search
4. **OpenAIClient**: Interfaces with OpenAI's APIs
5. **RetrievalSystem**: Combines retrieval and generation
6. **RAGSystem**: High-level interface for the complete RAG pipeline

## Database Schema

- `documents`: Stores original document content and metadata
- `embeddings`: Stores document chunks with vector embeddings
- Uses pgvector extension for efficient similarity search

## Customization

You can customize the system by:

1. **Adjusting chunk size and overlap** in the configuration
2. **Modifying the system prompt** for different use cases
3. **Adding custom metadata** to documents
4. **Implementing custom similarity thresholds**
5. **Adding document preprocessing** (e.g., cleaning, formatting)

## Troubleshooting

### Common Issues

1. **Database Connection Error**: Ensure PostgreSQL is running and credentials are correct
2. **pgvector Extension Missing**: Install the pgvector extension for your PostgreSQL version
3. **OpenAI API Error**: Verify your API key and check your OpenAI account limits
4. **Memory Issues**: Reduce chunk size or batch size for large documents

### Logs

The system uses Python's logging module. Set the log level to DEBUG for detailed information:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## License

This project is open source and available under the MIT License.
