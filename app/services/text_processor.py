import re
import tiktoken
from typing import List, Dict, Optional
from dataclasses import dataclass
from app.services.web_scraper import ScrapedDocument

@dataclass
class DocumentChunk:
    content: str
    metadata: Dict
    chunk_id: str
    token_count: int
    
class TextProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text processor for chunking documents.
        
        Args:
            chunk_size: Target size for each chunk in tokens
            chunk_overlap: Number of tokens to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Normalize line breaks
        text = re.sub(r'[ \t]+', ' ', text)       # Normalize spaces
        
        # Remove common navigation/UI elements
        text = re.sub(r'Skip to main content', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Table of contents', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Last updated:.*?\n', '', text, flags=re.IGNORECASE)
        
        # Clean up markdown artifacts
        text = re.sub(r'#{1,6}\s*$', '', text, flags=re.MULTILINE)  # Empty headers
        text = re.sub(r'^\s*[-*+]\s*$', '', text, flags=re.MULTILINE)  # Empty list items
        
        return text.strip()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken"""
        return len(self.tokenizer.encode(text))
    
    def split_by_headers(self, text: str) -> List[Dict]:
        """Split text by headers while preserving hierarchy"""
        
        sections = []
        current_section = {"content": "", "level": 0, "title": ""}
        
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Check if line is a header
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            
            if header_match:
                # Save previous section if it has content
                if current_section["content"].strip():
                    sections.append(current_section.copy())
                
                # Start new section
                level = len(header_match.group(1))
                title = header_match.group(2)
                current_section = {
                    "content": line + "\n",
                    "level": level,
                    "title": title
                }
            else:
                # Add to current section
                current_section["content"] += line + "\n"
        
        # Add final section
        if current_section["content"].strip():
            sections.append(current_section)
        
        return sections
    
    def chunk_by_tokens(self, text: str, preserve_paragraphs: bool = True) -> List[str]:
        """Split text into chunks by token count"""
        
        if self.count_tokens(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        
        if preserve_paragraphs:
            # Split by paragraphs first
            paragraphs = text.split('\n\n')
            current_chunk = ""
            
            for paragraph in paragraphs:
                # Check if adding this paragraph would exceed chunk size
                test_chunk = current_chunk + "\n\n" + paragraph if current_chunk else paragraph
                
                if self.count_tokens(test_chunk) <= self.chunk_size:
                    current_chunk = test_chunk
                else:
                    # Save current chunk if it has content
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    
                    # Start new chunk with current paragraph
                    # If single paragraph is too large, split it further
                    if self.count_tokens(paragraph) > self.chunk_size:
                        # Split by sentences
                        sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                        current_chunk = ""
                        
                        for sentence in sentences:
                            test_chunk = current_chunk + " " + sentence if current_chunk else sentence
                            
                            if self.count_tokens(test_chunk) <= self.chunk_size:
                                current_chunk = test_chunk
                            else:
                                if current_chunk:
                                    chunks.append(current_chunk.strip())
                                current_chunk = sentence
                    else:
                        current_chunk = paragraph
            
            # Add final chunk
            if current_chunk:
                chunks.append(current_chunk.strip())
        
        else:
            # Simple token-based splitting
            tokens = self.tokenizer.encode(text)
            
            for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
                chunk_tokens = tokens[i:i + self.chunk_size]
                chunk_text = self.tokenizer.decode(chunk_tokens)
                chunks.append(chunk_text)
        
        return chunks
    
    def create_overlapping_chunks(self, chunks: List[str]) -> List[str]:
        """Add overlap between chunks for better context preservation"""
        
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            if i == 0:
                # First chunk - no previous overlap needed
                overlapped_chunks.append(chunk)
            else:
                # Add overlap from previous chunk
                prev_chunk = chunks[i-1]
                prev_tokens = self.tokenizer.encode(prev_chunk)
                
                # Take last N tokens from previous chunk
                overlap_tokens = prev_tokens[-self.chunk_overlap:]
                overlap_text = self.tokenizer.decode(overlap_tokens)
                
                # Combine with current chunk
                combined_chunk = overlap_text + "\n\n" + chunk
                
                # Ensure combined chunk doesn't exceed size limit
                if self.count_tokens(combined_chunk) > self.chunk_size + self.chunk_overlap:
                    # Truncate current chunk to fit
                    current_tokens = self.tokenizer.encode(chunk)
                    max_current_tokens = self.chunk_size - len(overlap_tokens)
                    truncated_tokens = current_tokens[:max_current_tokens]
                    truncated_text = self.tokenizer.decode(truncated_tokens)
                    combined_chunk = overlap_text + "\n\n" + truncated_text
                
                overlapped_chunks.append(combined_chunk)
        
        return overlapped_chunks
    
    def process_document(self, doc: ScrapedDocument) -> List[DocumentChunk]:
        """Process a single document into chunks"""
        
        # Clean the text
        cleaned_text = self.clean_text(doc.content)
        
        if not cleaned_text.strip():
            return []
        
        # Split by headers first to preserve document structure
        sections = self.split_by_headers(cleaned_text)
        
        all_chunks = []
        
        for section_idx, section in enumerate(sections):
            section_text = section["content"]
            
            # Skip very short sections
            if self.count_tokens(section_text) < 50:
                continue
            
            # Chunk this section
            section_chunks = self.chunk_by_tokens(section_text)
            section_chunks = self.create_overlapping_chunks(section_chunks)
            
            # Create DocumentChunk objects
            for chunk_idx, chunk_text in enumerate(section_chunks):
                chunk_id = f"{doc.url}#section_{section_idx}_chunk_{chunk_idx}"
                
                metadata = {
                    "source_url": doc.url,
                    "title": doc.title,
                    "section": doc.section,
                    "section_title": section["title"],
                    "section_level": section["level"],
                    "chunk_index": chunk_idx,
                    "total_chunks": len(section_chunks)
                }
                
                chunk = DocumentChunk(
                    content=chunk_text,
                    metadata=metadata,
                    chunk_id=chunk_id,
                    token_count=self.count_tokens(chunk_text)
                )
                
                all_chunks.append(chunk)
        
        return all_chunks
    
    def process_documents(self, docs: List[ScrapedDocument]) -> List[DocumentChunk]:
        """Process multiple documents into chunks"""
        
        all_chunks = []
        
        print(f"Processing {len(docs)} documents...")
        
        for i, doc in enumerate(docs):
            try:
                chunks = self.process_document(doc)
                all_chunks.extend(chunks)
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{len(docs)} documents")
                
            except Exception as e:
                print(f"Error processing document {doc.url}: {str(e)}")
                continue
        
        print(f"Created {len(all_chunks)} chunks from {len(docs)} documents")
        
        # Print statistics
        token_counts = [chunk.token_count for chunk in all_chunks]
        if token_counts:
            print(f"Token count stats:")
            print(f"  Average: {sum(token_counts) / len(token_counts):.1f}")
            print(f"  Min: {min(token_counts)}")
            print(f"  Max: {max(token_counts)}")
        
        return all_chunks
    
    def filter_chunks(self, chunks: List[DocumentChunk], 
                     min_tokens: int = 100, 
                     max_tokens: int = 1500) -> List[DocumentChunk]:
        """Filter chunks by token count and quality"""
        
        filtered_chunks = []
        
        for chunk in chunks:
            # Skip chunks that are too small or too large
            if chunk.token_count < min_tokens or chunk.token_count > max_tokens:
                continue
            
            # Skip chunks with mostly code or very repetitive content
            content_lower = chunk.content.lower()
            
            # Skip if mostly code blocks
            code_ratio = content_lower.count('```') / max(len(content_lower), 1) * 100
            if code_ratio > 5:  # More than 5% code markers
                continue
            
            # Skip if too much repetition
            words = content_lower.split()
            if len(words) > 10:
                unique_words = len(set(words))
                if unique_words / len(words) < 0.3:  # Less than 30% unique words
                    continue
            
            filtered_chunks.append(chunk)
        
        print(f"Filtered {len(chunks)} chunks down to {len(filtered_chunks)}")
        return filtered_chunks

# Utility function for easy usage
def process_scraped_documents(docs: List[ScrapedDocument], 
                            chunk_size: int = 1000,
                            chunk_overlap: int = 200) -> List[DocumentChunk]:
    """
    Process scraped documents into chunks ready for embedding.
    
    Args:
        docs: List of scraped documents
        chunk_size: Target tokens per chunk
        chunk_overlap: Overlap tokens between chunks
    
    Returns:
        List of processed document chunks
    """
    
    processor = TextProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = processor.process_documents(docs)
    chunks = processor.filter_chunks(chunks)
    
    return chunks