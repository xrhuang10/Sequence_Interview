"""
Custom exceptions for the RAG system.
Provides specific error types for better error handling.
"""

class RAGSystemError(Exception):
    """Base exception for RAG system errors."""
    pass

class DocumentProcessingError(RAGSystemError):
    """Raised when document processing fails."""
    pass

class VectorStoreError(RAGSystemError):
    """Raised when vector store operations fail."""
    pass

class RetrievalError(RAGSystemError):
    """Raised when retrieval operations fail."""
    pass

class ConfigurationError(RAGSystemError):
    """Raised when configuration is invalid."""
    pass
