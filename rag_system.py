from typing import List, Dict, Any, Optional
import logging
from retrieval_system import RetrievalSystem
from database import DatabaseManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    """
    Main RAG (Retrieval-Augmented Generation) System
    
    This class provides a high-level interface for:
    1. Adding documents to the knowledge base
    2. Querying the knowledge base with natural language questions
    3. Getting AI-generated answers based on retrieved context
    """
    
    def __init__(self):
        self.retrieval_system = RetrievalSystem()
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database tables if they don't exist"""
        try:
            db_manager = DatabaseManager()
            db_manager.create_tables()
            db_manager.close()
            logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
            raise
    
    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> int:
        """
        Add a single document to the knowledge base
        
        Args:
            content: The text content of the document
            metadata: Optional metadata dictionary (e.g., {'title': 'Document Title', 'author': 'Author Name'})
        
        Returns:
            int: The ID of the added document
        """
        return self.retrieval_system.add_document(content, metadata)
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """
        Add multiple documents to the knowledge base
        
        Args:
            documents: List of dictionaries with 'content' and optional 'metadata' keys
        
        Returns:
            List[int]: List of document IDs
        """
        return self.retrieval_system.add_documents(documents)
    
    def query(self, question: str, max_docs: int = 5, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Query the knowledge base with a natural language question
        
        Args:
            question: The question to ask
            max_docs: Maximum number of documents to retrieve for context
            system_prompt: Optional custom system prompt for the AI
        
        Returns:
            Dict containing:
            - query: The original question
            - answer: AI-generated answer
            - retrieved_documents: List of retrieved document chunks
            - context_used: Boolean indicating if context was used
            - num_documents_retrieved: Number of documents retrieved
        """
        return self.retrieval_system.retrieve_and_generate(question, max_docs, system_prompt)
    
    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant documents without generating an answer
        
        Args:
            query: Search query
            limit: Maximum number of results to return
        
        Returns:
            List of relevant document chunks with similarity scores
        """
        return self.retrieval_system.search_only(query, limit)
    
    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific document by its ID
        
        Args:
            document_id: The ID of the document to retrieve
        
        Returns:
            Document data or None if not found
        """
        return self.retrieval_system.get_document(document_id)
    
    def delete_document(self, document_id: int) -> bool:
        """
        Delete a document from the knowledge base
        
        Args:
            document_id: The ID of the document to delete
        
        Returns:
            True if deleted successfully, False otherwise
        """
        return self.retrieval_system.delete_document(document_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base
        
        Returns:
            Dictionary with document_count and embedding_count
        """
        return self.retrieval_system.get_stats()
    
    def close(self):
        """Close database connections"""
        self.retrieval_system.close()
        logger.info("RAG system closed")
