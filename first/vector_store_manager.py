"""
Vector store management module for the RAG system.
Handles OpenAI vector store creation, file uploads, and batch processing.
"""

import os
import json
import tempfile
import time
from typing import List, Optional
from openai import OpenAI
from openai.types.batch import Batch

from config import config
from logger import logger
from exceptions import VectorStoreError

class VectorStoreManager:
    """Manages OpenAI vector store operations."""
    
    def __init__(self, client: OpenAI):
        self.client = client
    
    def create_vector_store(self, name: Optional[str] = None) -> str:
        """
        Create a new vector store.
        
        Args:
            name: Optional name for the vector store
            
        Returns:
            Vector store ID
            
        Raises:
            VectorStoreError: If vector store creation fails
        """
        try:
            store_name = name or config.vector_store_name
            logger.info(f"Creating vector store: {store_name}")
            
            vector_store = self.client.vector_stores.create(name=store_name)
            logger.info(f"Successfully created vector store: {vector_store.id}")
            
            return vector_store.id
            
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            raise VectorStoreError(f"Failed to create vector store: {e}")
    
    def upload_chunks_to_vector_store(self, chunks: List[str], vector_store_id: str) -> str:
        """
        Upload chunks to a vector store.
        
        Args:
            chunks: List of text chunks to upload
            vector_store_id: Target vector store ID
            
        Returns:
            Batch ID for tracking processing
            
        Raises:
            VectorStoreError: If upload fails
        """
        try:
            if not chunks:
                raise VectorStoreError("No chunks provided for upload")
            
            logger.info(f"Uploading {len(chunks)} chunks to vector store {vector_store_id}")
            
            file_ids = []
            temp_files = []  # Track temp files for cleanup
            
            try:
                # Create and upload files for each chunk
                for i, chunk in enumerate(chunks):
                    try:
                        # Create chunk data structure
                        chunk_data = {
                            "content": chunk,
                            "chunk_id": i,
                            "metadata": {
                                "source": "pdf_documents",
                                "chunk_index": i,
                                "total_chunks": len(chunks)
                            }
                        }
                        
                        # Create temporary file
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
                            json.dump(chunk_data, temp_file, indent=2)
                            temp_file_path = temp_file.name
                            temp_files.append(temp_file_path)
                        
                        # Upload file to OpenAI
                        with open(temp_file_path, 'rb') as file:
                            uploaded_file = self.client.files.create(
                                file=file,
                                purpose='assistants'
                            )
                        
                        file_ids.append(uploaded_file.id)
                        
                        if (i + 1) % 10 == 0:  # Log progress every 10 chunks
                            logger.info(f"Uploaded {i + 1}/{len(chunks)} chunks")
                    
                    except Exception as e:
                        logger.error(f"Failed to upload chunk {i}: {e}")
                        raise VectorStoreError(f"Failed to upload chunk {i}: {e}")
                
                logger.info(f"Successfully uploaded {len(file_ids)} files")
                
                # Create batch for processing
                batch = self.client.vector_stores.file_batches.create(
                    vector_store_id=vector_store_id,
                    file_ids=file_ids
                )
                
                logger.info(f"Created batch {batch.id} for processing {len(file_ids)} files")
                return batch.id
                
            finally:
                # Clean up temporary files
                for temp_file in temp_files:
                    try:
                        os.unlink(temp_file)
                    except Exception as e:
                        logger.warning(f"Failed to delete temp file {temp_file}: {e}")
            
        except Exception as e:
            logger.error(f"Failed to upload chunks: {e}")
            raise VectorStoreError(f"Failed to upload chunks: {e}")
    
    def wait_for_batch_completion(self, vector_store_id: str, batch_id: str) -> bool:
        """
        Wait for batch processing to complete.
        
        Args:
            vector_store_id: Vector store ID
            batch_id: Batch ID to monitor
            
        Returns:
            True if batch completed successfully, False otherwise
            
        Raises:
            VectorStoreError: If batch monitoring fails
        """
        try:
            logger.info(f"Waiting for batch {batch_id} to complete...")
            
            retries = 0
            while retries < config.max_batch_retries:
                try:
                    batch_status = self.client.vector_stores.file_batches.retrieve(
                        vector_store_id=vector_store_id,
                        batch_id=batch_id
                    )
                    
                    if batch_status.status == "completed":
                        logger.info("Batch processing completed successfully!")
                        return True
                    elif batch_status.status == "failed":
                        logger.error("Batch processing failed!")
                        return False
                    else:
                        logger.info(f"Batch status: {batch_status.status}, waiting...")
                        time.sleep(config.batch_wait_time)
                        retries += 1
                
                except Exception as e:
                    logger.error(f"Error checking batch status: {e}")
                    retries += 1
                    time.sleep(config.batch_wait_time)
            
            logger.error(f"Batch processing timed out after {config.max_batch_retries} retries")
            return False
            
        except Exception as e:
            logger.error(f"Failed to monitor batch: {e}")
            raise VectorStoreError(f"Failed to monitor batch: {e}")
    
    def save_vector_store_id(self, vector_store_id: str) -> None:
        """
        Save vector store ID to file for future use.
        
        Args:
            vector_store_id: Vector store ID to save
            
        Raises:
            VectorStoreError: If saving fails
        """
        try:
            with open(config.vector_store_id_file, "w") as f:
                f.write(vector_store_id)
            logger.info(f"Saved vector store ID to {config.vector_store_id_file}")
            
        except Exception as e:
            logger.error(f"Failed to save vector store ID: {e}")
            raise VectorStoreError(f"Failed to save vector store ID: {e}")
    
    def get_existing_vector_store_id(self) -> Optional[str]:
        """
        Get existing vector store ID from file.
        
        Returns:
            Vector store ID if file exists, None otherwise
        """
        try:
            if os.path.exists(config.vector_store_id_file):
                with open(config.vector_store_id_file, "r") as f:
                    vector_store_id = f.read().strip()
                logger.info(f"Found existing vector store ID: {vector_store_id}")
                return vector_store_id
            return None
            
        except Exception as e:
            logger.warning(f"Failed to read vector store ID file: {e}")
            return None
