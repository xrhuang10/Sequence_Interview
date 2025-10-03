"""
Document processing module for the RAG system.
Handles PDF text extraction and text chunking with proper error handling.
"""

import os
import fitz  # PyMuPDF
from typing import List, Dict, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import config
from logger import logger
from exceptions import DocumentProcessingError

class DocumentProcessor:
    """Handles document processing operations."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
    
    def extract_text_from_pdfs(self) -> Tuple[List[Dict], List[str]]:
        """
        Extract text from all PDF files in the docs directory.
        
        Returns:
            Tuple of (texts, document_names)
            
        Raises:
            DocumentProcessingError: If document processing fails
        """
        try:
            texts = []
            document_names = []
            
            if not os.path.exists(config.docs_directory):
                raise DocumentProcessingError(f"Docs directory not found: {config.docs_directory}")
            
            pdf_files = [f for f in os.listdir(config.docs_directory) if f.endswith('.pdf')]
            
            if not pdf_files:
                logger.warning(f"No PDF files found in {config.docs_directory}")
                return texts, document_names
            
            logger.info(f"Processing {len(pdf_files)} PDF files")
            
            for file in pdf_files:
                try:
                    file_path = os.path.join(config.docs_directory, file)
                    logger.info(f"Processing {file}")
                    
                    with fitz.open(file_path) as pdf_document:
                        if len(pdf_document) == 0:
                            logger.warning(f"Empty PDF file: {file}")
                            continue
                        
                        # Extract text from each page
                        page_texts = []
                        for page_num in range(len(pdf_document)):
                            try:
                                page = pdf_document[page_num]
                                page_text = page.get_text()
                                if page_text.strip():  # Only add non-empty pages
                                    page_texts.append(page_text)
                            except Exception as e:
                                logger.warning(f"Failed to extract text from page {page_num} of {file}: {e}")
                                continue
                        
                        if not page_texts:
                            logger.warning(f"No text extracted from {file}")
                            continue
                        
                        # Combine all pages into one document
                        full_text = "\n".join(page_texts)
                        
                        texts.append({
                            "content": full_text,
                            "filename": file,
                            "page_count": len(page_texts),
                            "text_length": len(full_text)
                        })
                        document_names.append(file)
                        
                        logger.info(f"Successfully processed {file}: {len(page_texts)} pages, {len(full_text)} characters")
                
                except Exception as e:
                    logger.error(f"Failed to process {file}: {e}")
                    raise DocumentProcessingError(f"Failed to process {file}: {e}")
            
            logger.info(f"Successfully processed {len(texts)} documents")
            return texts, document_names
            
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            raise DocumentProcessingError(f"Document processing failed: {e}")
    
    def chunk_documents(self, documents: List[Dict]) -> List[str]:
        """
        Chunk documents into smaller pieces for embedding.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of text chunks
            
        Raises:
            DocumentProcessingError: If chunking fails
        """
        try:
            if not documents:
                logger.warning("No documents to chunk")
                return []
            
            all_chunks = []
            total_chunks = 0
            
            for doc in documents:
                try:
                    content = doc.get("content", "")
                    if not content.strip():
                        logger.warning(f"Skipping empty document: {doc.get('filename', 'unknown')}")
                        continue
                    
                    chunks = self.text_splitter.split_text(content)
                    all_chunks.extend(chunks)
                    total_chunks += len(chunks)
                    
                    logger.info(f"Chunked {doc.get('filename', 'unknown')}: {len(chunks)} chunks")
                
                except Exception as e:
                    logger.error(f"Failed to chunk document {doc.get('filename', 'unknown')}: {e}")
                    raise DocumentProcessingError(f"Failed to chunk document: {e}")
            
            logger.info(f"Successfully created {total_chunks} chunks from {len(documents)} documents")
            return all_chunks
            
        except Exception as e:
            logger.error(f"Document chunking failed: {e}")
            raise DocumentProcessingError(f"Document chunking failed: {e}")
