import openai
from typing import List, Dict, Any, Optional
import logging
from config import OPENAI_API_KEY, OPENAI_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OpenAIClient:
    def __init__(self):
        openai.api_key = OPENAI_API_KEY
        self.model = OPENAI_MODEL
    
    def generate_response(self, 
                         query: str, 
                         context_documents: List[Dict[str, Any]], 
                         system_prompt: Optional[str] = None) -> str:
        """
        Generate a response using OpenAI's chat completion API with retrieved context
        """
        try:
            # Prepare context from retrieved documents
            context = self._prepare_context(context_documents)
            
            # Create system prompt
            if system_prompt is None:
                system_prompt = """You are a helpful assistant that answers questions based on the provided context. 
                Use the context information to provide accurate and relevant answers. 
                If the context doesn't contain enough information to answer the question, 
                say so and provide what information you can."""
            
            # Create messages for the chat completion
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
            ]
            
            # Make API call
            response = openai.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content
            logger.info(f"Generated response for query: {query[:50]}...")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def _prepare_context(self, context_documents: List[Dict[str, Any]]) -> str:
        """
        Prepare context string from retrieved documents
        """
        if not context_documents:
            return "No relevant context found."
        
        context_parts = []
        for i, doc in enumerate(context_documents, 1):
            content = doc.get('content', '')
            similarity = doc.get('similarity', 0)
            context_parts.append(f"Document {i} (similarity: {similarity:.3f}):\n{content}\n")
        
        return "\n".join(context_parts)
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a given text
        """
        try:
            response = openai.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def chat_completion(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Generic chat completion method
        """
        try:
            response = openai.chat.completions.create(
                model=self.model,
                messages=messages,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error in chat completion: {e}")
            raise
