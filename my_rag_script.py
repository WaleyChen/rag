#!/usr/bin/env python3
"""
Your custom RAG interaction script
"""

from rag_system import RAGSystem

def main():
    # Initialize the system
    rag = RAGSystem()
    
    # Add your documents
    documents = [
        "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data.",
        "Python is a popular programming language for data science and machine learning.",
        "PostgreSQL is a powerful open-source database system with vector capabilities."
    ]
    
    for doc in documents:
        rag.add_document(doc)
    
    # Interactive questions
    questions = [
        "What is machine learning?",
        "What programming language is good for data science?",
        "Tell me about databases"
    ]
    
    for question in questions:
        print(f"\nQ: {question}")
        result = rag.query(question)
        print(f"A: {result['answer']}")
        print(f"Documents retrieved: {result['num_documents_retrieved']}")
    
    # Get system stats
    stats = rag.get_stats()
    print(f"\nSystem Stats:")
    print(f"Total documents: {stats['document_count']}")
    print(f"Total embeddings: {stats['embedding_count']}")
    
    # Close the system
    rag.close()

if __name__ == "__main__":
    main()
