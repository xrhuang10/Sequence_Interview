"""
Main application for the RAG system.
Orchestrates the document processing, vector store management, and querying.
"""

import os
import sys
from typing import Optional
from openai import OpenAI

from config import config, Config
from logger import logger
from exceptions import RAGSystemError, ConfigurationError, DocumentProcessingError, VectorStoreError
from document_processor import DocumentProcessor
from vector_store_manager import VectorStoreManager
from rag_system import RAGSystem

class RAGApplication:
    """Main RAG application class."""
    
    def __init__(self):
        self.client: Optional[OpenAI] = None
        self.document_processor: Optional[DocumentProcessor] = None
        self.vector_store_manager: Optional[VectorStoreManager] = None
        self.rag_system: Optional[RAGSystem] = None
    
    def initialize(self) -> None:
        """Initialize the RAG application components."""
        try:
            logger.info("Initializing RAG application...")
            
            # Validate configuration
            config.validate()
            
            # Initialize OpenAI client
            self.client = OpenAI(api_key=config.openai_api_key)
            logger.info("OpenAI client initialized")
            
            # Initialize components
            self.document_processor = DocumentProcessor()
            self.vector_store_manager = VectorStoreManager(self.client)
            self.rag_system = RAGSystem(self.client)
            
            logger.info("RAG application initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG application: {e}")
            raise RAGSystemError(f"Initialization failed: {e}")
    
    def setup_vector_store(self, force_recreate: bool = False) -> str:
        """
        Set up vector store with documents.
        
        Args:
            force_recreate: Whether to recreate vector store even if one exists
            
        Returns:
            Vector store ID
        """
        try:
            # Check for existing vector store
            if not force_recreate:
                existing_id = self.vector_store_manager.get_existing_vector_store_id()
                if existing_id:
                    return existing_id
            
            logger.info("Setting up new vector store...")
            
            # Extract text from PDFs
            documents, document_names = self.document_processor.extract_text_from_pdfs()
            
            if not documents:
                raise DocumentProcessingError("No documents found to process")
            
            # Chunk documents
            chunks = self.document_processor.chunk_documents(documents)
            
            if not chunks:
                raise DocumentProcessingError("No chunks created from documents")
            
            # Create vector store
            vector_store_id = self.vector_store_manager.create_vector_store()
            
            # Upload chunks
            batch_id = self.vector_store_manager.upload_chunks_to_vector_store(chunks, vector_store_id)
            
            # Wait for processing
            success = self.vector_store_manager.wait_for_batch_completion(vector_store_id, batch_id)
            
            if not success:
                raise VectorStoreError("Vector store processing failed")
            
            # Save vector store ID
            self.vector_store_manager.save_vector_store_id(vector_store_id)
            
            logger.info(f"Vector store setup completed: {vector_store_id}")
            return vector_store_id
            
        except Exception as e:
            logger.error(f"Failed to setup vector store: {e}")
            raise RAGSystemError(f"Vector store setup failed: {e}")
    
    def query(self, user_query: str, vector_store_id: Optional[str] = None) -> str:
        """
        Process a user query and return a response.
        
        Args:
            user_query: User's question
            vector_store_id: Optional vector store ID (will use existing if not provided)
            
        Returns:
            Generated response
        """
        try:
            if not user_query.strip():
                raise ConfigurationError("Query cannot be empty")
            
            # Get vector store ID
            if not vector_store_id:
                vector_store_id = self.vector_store_manager.get_existing_vector_store_id()
                if not vector_store_id:
                    raise ConfigurationError("No vector store available. Please run setup first.")
            
            logger.info(f"Processing query: '{user_query[:50]}...'")
            
            # Retrieve relevant chunks
            chunks = self.rag_system.retrieve_top_chunks(user_query, vector_store_id)
            
            # Build context-rich query
            context_query = self.rag_system.build_context_query(user_query, chunks)
            
            # Generate response
            response = self.rag_system.generate_response(context_query)
            
            logger.info("Query processed successfully")
            return response
            
        except Exception as e:
            logger.error(f"Failed to process query: {e}")
            raise RAGSystemError(f"Query processing failed: {e}")
    
    def run_interactive(self) -> None:
        """Run the application in interactive mode."""
        try:
            logger.info("Starting interactive mode...")
            
            # Setup vector store if needed
            vector_store_id = self.setup_vector_store()
            
            print("\n" + "="*50)
            print("RAG System Ready! Ask questions about your documents.")
            print("Type 'quit' or 'exit' to stop.")
            print("="*50 + "\n")
            
            while True:
                try:
                    user_query = input("Enter your question: ").strip()
                    
                    if user_query.lower() in ['quit', 'exit', 'q']:
                        print("Goodbye!")
                        break
                    
                    if not user_query:
                        print("Please enter a question.")
                        continue
                    
                    # Process query
                    response = self.query(user_query, vector_store_id)
                    
                    print(f"\nAnswer:\n{response}\n")
                    print("-" * 50 + "\n")
                
                except KeyboardInterrupt:
                    print("\nGoodbye!")
                    break
                except Exception as e:
                    logger.error(f"Error in interactive session: {e}")
                    print(f"Error: {e}\n")
        
        except Exception as e:
            logger.error(f"Failed to run interactive mode: {e}")
            raise RAGSystemError(f"Interactive mode failed: {e}")

def main():
    """Main entry point."""
    try:
        app = RAGApplication()
        app.initialize()
        app.run_interactive()
    
    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Application failed: {e}")
        print(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
