import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
import numpy as np
import json
from config import DATABASE_CONFIG
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self):
        self.connection = None
        self.connect()
    
    def connect(self):
        """Establish connection to PostgreSQL database"""
        try:
            self.connection = psycopg2.connect(**DATABASE_CONFIG)
            register_vector(self.connection)
            logger.info("Connected to PostgreSQL database")
        except Exception as e:
            logger.error(f"Error connecting to database: {e}")
            raise
    
    def create_tables(self):
        """Create necessary tables for RAG system"""
        try:
            cursor = self.connection.cursor()
            
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Create documents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Create embeddings table with vector column
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id SERIAL PRIMARY KEY,
                    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1536),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Create index for vector similarity search
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS embeddings_embedding_idx 
                ON embeddings USING ivfflat (embedding vector_cosine_ops) 
                WITH (lists = 100);
            """)
            
            self.connection.commit()
            logger.info("Database tables created successfully")
            
        except Exception as e:
            logger.error(f"Error creating tables: {e}")
            self.connection.rollback()
            raise
        finally:
            cursor.close()
    
    def insert_document(self, content, metadata=None):
        """Insert a document and return its ID"""
        try:
            cursor = self.connection.cursor()
            # Convert metadata dict to JSON string if it exists
            metadata_json = json.dumps(metadata) if metadata else None
            cursor.execute("""
                INSERT INTO documents (content, metadata) 
                VALUES (%s, %s) RETURNING id;
            """, (content, metadata_json))
            document_id = cursor.fetchone()[0]
            self.connection.commit()
            logger.info(f"Document inserted with ID: {document_id}")
            return document_id
        except Exception as e:
            logger.error(f"Error inserting document: {e}")
            self.connection.rollback()
            raise
        finally:
            cursor.close()
    
    def insert_embedding(self, document_id, chunk_index, content, embedding):
        """Insert an embedding for a document chunk"""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT INTO embeddings (document_id, chunk_index, content, embedding) 
                VALUES (%s, %s, %s, %s);
            """, (document_id, chunk_index, content, embedding))
            self.connection.commit()
        except Exception as e:
            logger.error(f"Error inserting embedding: {e}")
            self.connection.rollback()
            raise
        finally:
            cursor.close()
    
    def search_similar_embeddings(self, query_embedding, limit=5):
        """Search for similar embeddings using cosine similarity"""
        try:
            cursor = self.connection.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cursor.execute("""
                SELECT 
                    e.content,
                    e.document_id,
                    e.chunk_index,
                    d.metadata,
                    1 - (e.embedding <=> %s::vector) as similarity
                FROM embeddings e
                LEFT JOIN documents d ON e.document_id = d.id
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s;
            """, (query_embedding, query_embedding, limit))
            
            results = cursor.fetchall()
            logger.info(f"Found {len(results)} similar embeddings")
            return results
        except Exception as e:
            logger.error(f"Error searching embeddings: {e}")
            raise
        finally:
            cursor.close()
    
    def get_document_by_id(self, document_id):
        """Retrieve a document by its ID"""
        try:
            cursor = self.connection.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cursor.execute("""
                SELECT * FROM documents WHERE id = %s;
            """, (document_id,))
            result = cursor.fetchone()
            return result
        except Exception as e:
            logger.error(f"Error retrieving document: {e}")
            raise
        finally:
            cursor.close()
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")
