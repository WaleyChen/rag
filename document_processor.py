import tiktoken
import openai
from typing import List, Dict, Any
import logging
from config import OPENAI_API_KEY, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self):
        openai.api_key = OPENAI_API_KEY
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def chunk_text(self, text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
        """
        Split text into overlapping chunks based on token count
        """
        tokens = self.encoding.encode(text)
        chunks = []
        
        start = 0
        while start < len(tokens):
            end = start + chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move start position with overlap
            start = end - chunk_overlap
            if start >= len(tokens):
                break
        
        logger.info(f"Text chunked into {len(chunks)} pieces")
        return chunks
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a given text using OpenAI's embedding model
        """
        try:
            response = openai.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text
            )
            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding for text of length {len(text)}")
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch
        """
        try:
            response = openai.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )
            embeddings = [data.embedding for data in response.data]
            logger.info(f"Generated {len(embeddings)} embeddings in batch")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            raise
    
    def process_document(self, content: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a document by chunking it and generating embeddings
        """
        if metadata is None:
            metadata = {}
        
        # Chunk the document
        chunks = self.chunk_text(content)
        
        # Generate embeddings for all chunks
        embeddings = self.generate_embeddings_batch(chunks)
        
        result = {
            'chunks': chunks,
            'embeddings': embeddings,
            'metadata': metadata,
            'chunk_count': len(chunks)
        }
        
        logger.info(f"Processed document with {len(chunks)} chunks")
        return result
    
    def get_token_count(self, text: str) -> int:
        """
        Get the number of tokens in a text
        """
        return len(self.encoding.encode(text))
