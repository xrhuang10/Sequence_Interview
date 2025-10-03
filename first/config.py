"""
Configuration module for the RAG system.
Centralizes all configuration settings and environment variables.
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    """Configuration class for the RAG system."""
    
    # OpenAI Configuration
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    # Text Processing Configuration
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "10000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    max_retrieval_results: int = int(os.getenv("MAX_RETRIEVAL_RESULTS", "10"))
    
    # File Paths
    docs_directory: str = os.getenv("DOCS_DIRECTORY", "docs")
    vector_store_id_file: str = os.getenv("VECTOR_STORE_ID_FILE", "vector_store_id.txt")
    
    # Vector Store Configuration
    vector_store_name: str = os.getenv("VECTOR_STORE_NAME", "Sequence Interview Prep")
    
    # Processing Configuration
    batch_wait_time: int = int(os.getenv("BATCH_WAIT_TIME", "2"))
    max_batch_retries: int = int(os.getenv("MAX_BATCH_RETRIES", "30"))
    
    def validate(self) -> None:
        """Validate configuration settings."""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        
        if not os.path.exists(self.docs_directory):
            raise FileNotFoundError(f"Docs directory not found: {self.docs_directory}")

# Global config instance
config = Config()
