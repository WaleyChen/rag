from typing import List, Dict, Any, Optional
import logging
from database import DatabaseManager
from document_processor import DocumentProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        self.db_manager = DatabaseManager()
        self.doc_processor = DocumentProcessor()
    
    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> int:
        """
        Add a document to the vector store
        """
        try:
            # Process the document (chunk and generate embeddings)
            processed_doc = self.doc_processor.process_document(content, metadata)
            
            # Insert document into database
            document_id = self.db_manager.insert_document(content, metadata)
            
            # Insert embeddings for each chunk
            for i, (chunk, embedding) in enumerate(zip(processed_doc['chunks'], processed_doc['embeddings'])):
                self.db_manager.insert_embedding(document_id, i, chunk, embedding)
            
            logger.info(f"Successfully added document {document_id} with {len(processed_doc['chunks'])} chunks")
            return document_id
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """
        Add multiple documents to the vector store
        """
        document_ids = []
        for doc in documents:
            content = doc.get('content', '')
            metadata = doc.get('metadata', {})
            doc_id = self.add_document(content, metadata)
            document_ids.append(doc_id)
        
        logger.info(f"Successfully added {len(document_ids)} documents")
        return document_ids
    
    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents using vector similarity
        """
        try:
            # Generate embedding for the query
            query_embedding = self.doc_processor.generate_embedding(query)
            
            # Search for similar embeddings
            results = self.db_manager.search_similar_embeddings(query_embedding, limit)
            
            # Convert results to a more usable format
            search_results = []
            for result in results:
                search_results.append({
                    'content': result['content'],
                    'document_id': result['document_id'],
                    'chunk_index': result['chunk_index'],
                    'metadata': result['metadata'],
                    'similarity': float(result['similarity']) if result['similarity'] is not None else 0.0
                })
            
            logger.info(f"Found {len(search_results)} similar documents")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            raise
    
    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieve a document by its ID
        """
        try:
            result = self.db_manager.get_document_by_id(document_id)
            if result:
                return dict(result)
            return None
        except Exception as e:
            logger.error(f"Error retrieving document: {e}")
            raise
    
    def delete_document(self, document_id: int) -> bool:
        """
        Delete a document and all its embeddings
        """
        try:
            cursor = self.db_manager.connection.cursor()
            cursor.execute("DELETE FROM documents WHERE id = %s;", (document_id,))
            deleted_count = cursor.rowcount
            self.db_manager.connection.commit()
            cursor.close()
            
            if deleted_count > 0:
                logger.info(f"Successfully deleted document {document_id}")
                return True
            else:
                logger.warning(f"Document {document_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            self.db_manager.connection.rollback()
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store
        """
        try:
            cursor = self.db_manager.connection.cursor()
            
            # Count documents
            cursor.execute("SELECT COUNT(*) FROM documents;")
            doc_count = cursor.fetchone()[0]
            
            # Count embeddings
            cursor.execute("SELECT COUNT(*) FROM embeddings;")
            embedding_count = cursor.fetchone()[0]
            
            cursor.close()
            
            return {
                'document_count': doc_count,
                'embedding_count': embedding_count
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            raise
    
    def close(self):
        """
        Close database connection
        """
        self.db_manager.close()
