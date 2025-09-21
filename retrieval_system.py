from typing import List, Dict, Any, Optional
import logging
from vector_store import VectorStore
from openai_client import OpenAIClient
from config import MAX_RETRIEVAL_DOCS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrievalSystem:
    def __init__(self):
        self.vector_store = VectorStore()
        self.openai_client = OpenAIClient()
    
    def retrieve_and_generate(self, 
                             query: str, 
                             max_docs: int = MAX_RETRIEVAL_DOCS,
                             system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieve relevant documents and generate a response
        """
        try:
            # Step 1: Retrieve relevant documents
            retrieved_docs = self.vector_store.search(query, limit=max_docs)
            
            if not retrieved_docs:
                return {
                    'query': query,
                    'answer': "I couldn't find any relevant information to answer your question.",
                    'retrieved_documents': [],
                    'context_used': False,
                    'num_documents_retrieved': 0
                }
            
            # Step 2: Generate response using retrieved context
            answer = self.openai_client.generate_response(
                query=query,
                context_documents=retrieved_docs,
                system_prompt=system_prompt
            )
            
            result = {
                'query': query,
                'answer': answer,
                'retrieved_documents': retrieved_docs,
                'context_used': True,
                'num_documents_retrieved': len(retrieved_docs)
            }
            
            logger.info(f"Successfully processed query with {len(retrieved_docs)} retrieved documents")
            return result
            
        except Exception as e:
            logger.error(f"Error in retrieve and generate: {e}")
            raise
    
    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> int:
        """
        Add a document to the knowledge base
        """
        return self.vector_store.add_document(content, metadata)
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """
        Add multiple documents to the knowledge base
        """
        return self.vector_store.add_documents(documents)
    
    def search_only(self, query: str, limit: int = MAX_RETRIEVAL_DOCS) -> List[Dict[str, Any]]:
        """
        Search for relevant documents without generating a response
        """
        return self.vector_store.search(query, limit)
    
    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific document by ID
        """
        return self.vector_store.get_document(document_id)
    
    def delete_document(self, document_id: int) -> bool:
        """
        Delete a document from the knowledge base
        """
        return self.vector_store.delete_document(document_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base
        """
        return self.vector_store.get_stats()
    
    def close(self):
        """
        Close database connections
        """
        self.vector_store.close()
