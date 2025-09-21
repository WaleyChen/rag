#!/usr/bin/env python3
"""
Example usage of the RAG system

This script demonstrates how to:
1. Initialize the RAG system
2. Add documents to the knowledge base
3. Query the system with questions
4. Get AI-generated answers based on retrieved context
"""

import os
from rag_system import RAGSystem

def main():
    # Initialize the RAG system
    print("Initializing RAG system...")
    rag = RAGSystem()
    
    # Sample documents to add to the knowledge base
    sample_documents = [
        {
            "content": """
            Artificial Intelligence (AI) is a branch of computer science that aims to create 
            machines capable of intelligent behavior. AI systems can perform tasks that typically 
            require human intelligence, such as visual perception, speech recognition, 
            decision-making, and language translation. Machine learning is a subset of AI that 
            focuses on algorithms that can learn and improve from experience without being 
            explicitly programmed.
            """,
            "metadata": {
                "title": "Introduction to AI",
                "category": "technology",
                "author": "AI Expert"
            }
        },
        {
            "content": """
            PostgreSQL is a powerful, open-source relational database management system. 
            It supports both SQL (relational) and JSON (non-relational) querying. PostgreSQL 
            is ACID-compliant and has strong reliability, data integrity, and correctness. 
            It's widely used in web applications, data warehousing, and analytics. The pgvector 
            extension adds vector similarity search capabilities to PostgreSQL, making it 
            suitable for AI applications like RAG systems.
            """,
            "metadata": {
                "title": "PostgreSQL Overview",
                "category": "database",
                "author": "Database Expert"
            }
        },
        {
            "content": """
            Retrieval-Augmented Generation (RAG) is a technique that combines information 
            retrieval with text generation. RAG systems first retrieve relevant documents 
            from a knowledge base using vector similarity search, then use this retrieved 
            context to generate more accurate and relevant responses. This approach helps 
            overcome the limitations of large language models by providing them with 
            up-to-date and specific information from external sources.
            """,
            "metadata": {
                "title": "RAG Systems",
                "category": "ai",
                "author": "ML Researcher"
            }
        }
    ]
    
    # Add documents to the knowledge base
    print("\nAdding documents to knowledge base...")
    document_ids = rag.add_documents(sample_documents)
    print(f"Added {len(document_ids)} documents with IDs: {document_ids}")
    
    # Get system statistics
    stats = rag.get_stats()
    print(f"\nKnowledge base stats: {stats}")
    
    # Example queries
    queries = [
        "What is artificial intelligence?",
        "How does PostgreSQL work?",
        "Explain RAG systems and their benefits",
        "What is machine learning?",
        "How do vector databases work?"
    ]
    
    print("\n" + "="*80)
    print("QUERYING THE RAG SYSTEM")
    print("="*80)
    
    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        print("-" * 60)
        
        # Query the system
        result = rag.query(query)
        
        # Display results
        print(f"Answer: {result['answer']}")
        print(f"Documents retrieved: {result['num_documents_retrieved']}")
        print(f"Context used: {result['context_used']}")
        
        if result['retrieved_documents']:
            print("\nRetrieved document chunks:")
            for j, doc in enumerate(result['retrieved_documents'][:2], 1):  # Show first 2
                print(f"  {j}. Similarity: {doc['similarity']:.3f}")
                print(f"     Content: {doc['content'][:100]}...")
    
    # Demonstrate search-only functionality
    print("\n" + "="*80)
    print("SEARCH-ONLY FUNCTIONALITY")
    print("="*80)
    
    search_query = "database management"
    print(f"\nSearching for: {search_query}")
    search_results = rag.search(search_query, limit=3)
    
    for i, result in enumerate(search_results, 1):
        print(f"\nResult {i}:")
        print(f"  Similarity: {result['similarity']:.3f}")
        print(f"  Content: {result['content'][:150]}...")
        print(f"  Document ID: {result['document_id']}")
    
    # Clean up
    print("\nClosing RAG system...")
    rag.close()
    print("Done!")

if __name__ == "__main__":
    # Check for required environment variables
    if not os.getenv('OPENAI_API_KEY'):
        print("Error: OPENAI_API_KEY environment variable is required")
        print("Please set your OpenAI API key in a .env file or environment variable")
        exit(1)
    
    main()
