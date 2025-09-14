import time
import asyncio
import logging
from typing import List, Dict, Optional, Tuple
import json
from dataclasses import asdict

from pinecone import Pinecone, ServerlessSpec
from app.services.text_processor import DocumentChunk
from app.config import config

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, 
                 index_name: str = "atlan-docs",
                 dimension: int = 1024,  # multilingual-e5-large dimensions
                 environment: str = "us-east-1"):
        """
        Initialize vector store with Pinecone Inference for embeddings.
        
        Args:
            index_name: Name of the Pinecone index
            dimension: Embedding dimensions (1024 for multilingual-e5-large)
            environment: Pinecone environment
        """
        self.index_name = index_name
        self.dimension = dimension
        self.environment = environment
        
        # Initialize clients
        self.pinecone_client = None
        self.index = None
        
        # Embedding configuration
        self.embedding_model = "llama-text-embed-v2"
        self.embedding_batch_size = 96  # Pinecone batch limit
        self.embedding_delay = 1.0  # Rate limiting between batches
        
    def initialize_pinecone(self):
        """Initialize Pinecone client and index"""
        
        api_key = config.pinecone_api_key
        if not api_key:
            raise ValueError("PINECONE_API_KEY not found in .env file")
        
        # Initialize Pinecone
        self.pinecone_client = Pinecone(api_key=api_key)
        
        # Check if index exists, create if not
        existing_indexes = [index.name for index in self.pinecone_client.list_indexes()]
        
        if self.index_name not in existing_indexes:
            logger.info(f"Creating new Pinecone index: {self.index_name}")
            self.pinecone_client.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=self.environment
                )
            )
            
            # Wait for index to be ready
            logger.info("Waiting for index to be ready...")
            time.sleep(60)  # Serverless indexes take time to initialize
        
        # Connect to index
        self.index = self.pinecone_client.Index(self.index_name)
        logger.info(f"Connected to Pinecone index: {self.index_name}")
        
    def generate_embeddings(self, texts: List[str], input_type: str = "passage") -> List[List[float]]:
        """Generate embeddings using Pinecone Inference API"""
        
        if not self.pinecone_client:
            raise ValueError("Pinecone client not initialized")
        
        try:
            response = self.pinecone_client.inference.embed(
                model=self.embedding_model,
                inputs=texts,
                parameters={
                    "input_type": input_type,  # "passage" or "query"
                    "truncate": "END"  # Truncate from end if too long
                }
            )
            
            # Extract embeddings from response
            embeddings = [item.values for item in response]
            logger.info(f"Generated {len(embeddings)} embeddings using Pinecone Inference")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings with Pinecone: {str(e)}")
            raise
    
    async def embed_chunks_batch(self, chunks: List[DocumentChunk]) -> List[Dict]:
        """Generate embeddings for a batch of chunks using Pinecone Inference"""
        
        # Prepare texts for embedding
        texts = [chunk.content for chunk in chunks]
        
        # Generate embeddings using Pinecone Inference
        logger.info(f"Generating embeddings for {len(texts)} chunks using Pinecone Inference...")
        embeddings = self.generate_embeddings(texts, input_type="passage")
        
        # Prepare vectors for Pinecone
        vectors = []
        for i, chunk in enumerate(chunks):
            vector = {
                "id": chunk.chunk_id,
                "values": embeddings[i],
                "metadata": {
                    **chunk.metadata,
                    "content": chunk.content[:1000],  # Truncate for metadata storage
                    "token_count": chunk.token_count,
                    "embedding_model": self.embedding_model
                }
            }
            vectors.append(vector)
        
        return vectors
    
    async def upload_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Upload chunks to Pinecone in batches"""
        
        if not self.index:
            self.initialize_pinecone()
        
        total_chunks = len(chunks)
        logger.info(f"Uploading {total_chunks} chunks to Pinecone...")
        
        # Process in batches to respect rate limits
        for i in range(0, total_chunks, self.embedding_batch_size):
            batch = chunks[i:i + self.embedding_batch_size]
            batch_num = i // self.embedding_batch_size + 1
            total_batches = (total_chunks + self.embedding_batch_size - 1) // self.embedding_batch_size
            
            logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            try:
                # Generate embeddings for batch
                vectors = await self.embed_chunks_batch(batch)
                
                # Upload to Pinecone
                self.index.upsert(vectors=vectors)
                
                logger.info(f"Uploaded batch {batch_num}/{total_batches}")
                
                # Rate limiting delay
                if i + self.embedding_batch_size < total_chunks:
                    await asyncio.sleep(self.embedding_delay)
                    
            except Exception as e:
                logger.error(f"Error uploading batch {batch_num}: {str(e)}")
                continue
        
        # Verify upload
        stats = self.index.describe_index_stats()
        logger.info(f"Index stats after upload: {stats}")
        
        return True
    
    def search(self, 
              query: str, 
              top_k: int = 10,
              filter_dict: Optional[Dict] = None) -> List[Dict]:
        """Search for similar documents using Pinecone Inference for query embedding"""
        
        if not self.index:
            self.initialize_pinecone()
        
        # Generate query embedding using Pinecone Inference
        query_embedding = self.generate_embeddings([query], input_type="query")[0]
        
        # Search Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict
        )
        
        return results.matches
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the index"""
        
        if not self.index:
            self.initialize_pinecone()
        
        return self.index.describe_index_stats()
    
    def delete_all(self) -> bool:
        """Delete all vectors from the index"""
        
        if not self.index:
            self.initialize_pinecone()
        
        try:
            self.index.delete(delete_all=True)
            logger.info("Deleted all vectors from index")
            return True
        except Exception as e:
            logger.error(f"Error deleting vectors: {str(e)}")
            return False

class AtlanRAGRetriever:
    """High-level retriever for Atlan documentation"""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        
    def retrieve_relevant_docs(self, 
                             query: str, 
                             top_k: int = 5,
                             section_filter: Optional[str] = None) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            section_filter: Filter by section ("docs" or "developer")
        
        Returns:
            List of relevant documents with scores
        """
        
        # Prepare filter
        filter_dict = {}
        if section_filter:
            filter_dict["section"] = section_filter
        
        # Search
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            filter_dict=filter_dict if filter_dict else None
        )
        
        # Format results
        docs = []
        for match in results:
            doc = {
                "content": match.metadata.get("content", ""),
                "score": match.score,
                "source_url": match.metadata.get("source_url", ""),
                "title": match.metadata.get("title", ""),
                "section_title": match.metadata.get("section_title", ""),
                "section": match.metadata.get("section", ""),
                "chunk_id": match.id
            }
            docs.append(doc)
        
        return docs
    
    def retrieve_for_ticket_classification(self, ticket_topics: List[str]) -> List[Dict]:
        """Retrieve docs specifically for ticket topics"""
        
        # Map topics to search queries
        topic_queries = {
            "How-to": "how to setup configure guide tutorial",
            "Product": "features capabilities product overview",
            "API/SDK": "api endpoint authentication sdk python",
            "SSO": "sso saml authentication login oauth",
            "Connector": "connector integration database connection",
            "Lineage": "lineage data flow dependencies",
            "Glossary": "glossary terms business metadata"
        }
        
        all_docs = []
        
        for topic in ticket_topics:
            if topic in topic_queries:
                query = topic_queries[topic]
                
                # Determine which section to search
                section_filter = "developer" if topic == "API/SDK" else None
                
                docs = self.retrieve_relevant_docs(
                    query=query,
                    top_k=3,
                    section_filter=section_filter
                )
                
                # Add topic context
                for doc in docs:
                    doc["retrieved_for_topic"] = topic
                
                all_docs.extend(docs)
        
        # Remove duplicates and sort by score
        seen_urls = set()
        unique_docs = []
        
        for doc in sorted(all_docs, key=lambda x: x["score"], reverse=True):
            if doc["source_url"] not in seen_urls:
                seen_urls.add(doc["source_url"])
                unique_docs.append(doc)
        
        return unique_docs[:8]  # Return top 8 unique docs

# Utility functions
async def build_vector_index(scraped_docs: List, 
                           index_name: str = "atlan-docs") -> VectorStore:
    """
    Build vector index from scraped documents using Pinecone Inference.
    
    Args:
        scraped_docs: List of ScrapedDocument objects
        index_name: Name for Pinecone index
    
    Returns:
        Configured VectorStore instance
    """
    
    from app.services.text_processor import process_scraped_documents
    
    # Process documents into chunks
    logger.info("Processing documents into chunks...")
    chunks = process_scraped_documents(scraped_docs)
    
    if not chunks:
        raise ValueError("No chunks created from documents")
    
    # Initialize vector store
    vector_store = VectorStore(index_name=index_name)
    
    # Upload chunks
    await vector_store.upload_chunks(chunks)
    
    logger.info(f"Successfully built vector index with {len(chunks)} chunks using Pinecone Inference")
    return vector_store

def create_retriever(index_name: str = "atlan-docs") -> AtlanRAGRetriever:
    """Create a retriever instance"""
    
    vector_store = VectorStore(index_name=index_name)
    return AtlanRAGRetriever(vector_store)

# Testing function
def test_pinecone_inference():
    """Test Pinecone Inference embedding generation"""
    
    try:
        vector_store = VectorStore()
        vector_store.initialize_pinecone()
        
        # Test embedding generation
        test_texts = [
            "How to connect Snowflake to Atlan",
            "API authentication methods"
        ]
        
        embeddings = vector_store.generate_embeddings(test_texts)
        
        logger.info(f"Successfully generated {len(embeddings)} embeddings")
        logger.info(f"Embedding dimensions: {len(embeddings[0])}")
        
        return True
        
    except Exception as e:
        logger.error(f"Pinecone Inference test failed: {e}")
        return False

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Test Pinecone Inference
    success = test_pinecone_inference()
    print(f"Pinecone Inference test: {'PASSED' if success else 'FAILED'}")