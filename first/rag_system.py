"""
Core RAG system module.
Handles retrieval and generation with proper error handling and validation.
"""

from typing import List, Optional, Any
from openai import OpenAI

from config import config
from logger import logger
from exceptions import RetrievalError, ConfigurationError

class RAGSystem:
    """Core RAG system for retrieval and generation."""
    
    def __init__(self, client: OpenAI):
        self.client = client
    
    def retrieve_top_chunks(self, query: str, vector_store_id: str, k: Optional[int] = None) -> List[Any]:
        """
        Retrieve top k chunks from vector store for a given query.
        
        Args:
            query: Search query
            vector_store_id: Vector store ID
            k: Number of chunks to retrieve (defaults to config)
            
        Returns:
            List of retrieved chunks
            
        Raises:
            RetrievalError: If retrieval fails
            ConfigurationError: If query is invalid
        """
        try:
            # Validate inputs
            if not query or not query.strip():
                raise ConfigurationError("Query cannot be empty")
            
            if not vector_store_id:
                raise ConfigurationError("Vector store ID is required")
            
            k = k or config.max_retrieval_results
            
            logger.info(f"Retrieving top {k} chunks for query: '{query[:50]}...'")
            
            search_results = self.client.vector_stores.search(
                vector_store_id=vector_store_id,
                query=query.strip(),
                max_num_results=k
            )
            
            # Convert SyncPage to list
            chunks_list = list(search_results.data)
            
            logger.info(f"Successfully retrieved {len(chunks_list)} chunks")
            return chunks_list
            
        except Exception as e:
            logger.error(f"Failed to retrieve chunks: {e}")
            raise RetrievalError(f"Failed to retrieve chunks: {e}")
    
    def build_context_query(self, query: str, chunks: List[Any]) -> str:
        """
        Build a context-rich query from the original query and retrieved chunks.
        
        Args:
            query: Original user query
            chunks: Retrieved chunks
            
        Returns:
            Context-rich query string
            
        Raises:
            RetrievalError: If query building fails
        """
        try:
            if not chunks:
                logger.warning("No chunks provided for context building")
                return query
            
            chunk_texts = []
            
            for i, chunk in enumerate(chunks):
                try:
                    if hasattr(chunk, 'content') and chunk.content:
                        # Extract text from the content list
                        text_content = ""
                        for content_item in chunk.content:
                            if hasattr(content_item, 'text'):
                                text_content += content_item.text
                        
                        if text_content.strip():
                            chunk_texts.append(f"Context {i+1}:\n{text_content}")
                    else:
                        # Fallback to string representation
                        chunk_texts.append(f"Context {i+1}:\n{str(chunk)}")
                
                except Exception as e:
                    logger.warning(f"Failed to process chunk {i}: {e}")
                    continue
            
            if not chunk_texts:
                logger.warning("No valid chunk texts found")
                return query
            
            context_query = f"{query}\n\nRelevant Context:\n" + "\n\n".join(chunk_texts)
            
            logger.info(f"Built context query with {len(chunk_texts)} chunks")
            return context_query
            
        except Exception as e:
            logger.error(f"Failed to build context query: {e}")
            raise RetrievalError(f"Failed to build context query: {e}")
    
    def generate_response(self, query: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate a response using the language model.
        
        Args:
            query: Context-rich query
            system_prompt: Optional system prompt
            
        Returns:
            Generated response
            
        Raises:
            RetrievalError: If generation fails
        """
        try:
            if not query.strip():
                raise ConfigurationError("Query cannot be empty")
            
            messages = [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": query}
            ]
            
            logger.info(f"Generating response using model: {config.model_name}")
            
            response = self.client.chat.completions.create(
                model=config.model_name,
                messages=messages,
                temperature=0.1  # Low temperature for more consistent responses
            )
            
            generated_text = response.choices[0].message.content
            
            logger.info("Successfully generated response")
            return generated_text
            
        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            raise RetrievalError(f"Failed to generate response: {e}")
