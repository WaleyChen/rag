#!/usr/bin/env python3
"""
Command Line Interface for RAG System
"""

import sys
from rag_system import RAGSystem

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python rag_cli.py add 'Your document content here'")
        print("  python rag_cli.py query 'Your question here'")
        print("  python rag_cli.py stats")
        return
    
    command = sys.argv[1].lower()
    rag = RAGSystem()
    
    try:
        if command == "add":
            if len(sys.argv) < 3:
                print("Error: Please provide document content")
                return
            content = sys.argv[2]
            doc_id = rag.add_document(content)
            print(f"Document added with ID: {doc_id}")
            
        elif command == "query":
            if len(sys.argv) < 3:
                print("Error: Please provide a question")
                return
            question = sys.argv[2]
            result = rag.query(question)
            print(f"Answer: {result['answer']}")
            print(f"Documents retrieved: {result['num_documents_retrieved']}")
            
        elif command == "stats":
            stats = rag.get_stats()
            print(f"Documents: {stats['document_count']}")
            print(f"Embeddings: {stats['embedding_count']}")
            
        else:
            print(f"Unknown command: {command}")
            
    finally:
        rag.close()

if __name__ == "__main__":
    main()
