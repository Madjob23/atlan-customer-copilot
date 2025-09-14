import logging
import tiktoken
from typing import List, Dict, Optional
from dataclasses import dataclass

from app.services.vector_store import AtlanRAGRetriever, create_retriever
from app.services.groq_client import GroqClient
from app.config import config
from groq import Groq

# Set up logging
logger = logging.getLogger(__name__)

@dataclass
class RAGResponse:
    answer: str
    sources: List[Dict]
    confidence: float
    retrieval_count: int
    error: Optional[str] = None

class AtlanRAGGenerator:
    """RAG system for generating responses to Atlan support queries"""
    
    def __init__(self, index_name: str = "atlan-docs"):
        """
        Initialize RAG generator.
        
        Args:
            index_name: Name of the Pinecone index to use
        """
        self.index_name = index_name
        self.retriever = None
        self.groq_client = None
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Initialize clients with error handling
        self._initialize_clients()
        
    def _initialize_clients(self):
        """Initialize clients with proper error handling"""
        try:
            # Initialize retriever
            self.retriever = create_retriever(self.index_name)
            logger.info(f"Successfully initialized retriever for index: {self.index_name}")
        except Exception as e:
            logger.error(f"Failed to initialize retriever: {e}")
            self.retriever = None
        
        try:
            # Initialize Groq client
            groq_api_key = config.groq_api_key
            if groq_api_key:
                self.groq_client = Groq(api_key=groq_api_key)
                logger.info("Successfully initialized Groq client")
            else:
                logger.warning("GROQ_API_KEY not found in .env file")
                self.groq_client = None
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            self.groq_client = None
    
    def count_tokens(self, text: str) -> int:
        """Accurately count tokens using tiktoken"""
        try:
            return len(self.tokenizer.encode(text))
        except Exception:
            # Fallback to rough estimation
            return len(text) // 4
    
    def build_context(self, docs: List[Dict], max_tokens: int = 3000) -> str:
        """Build context string from retrieved documents with accurate token counting"""
        
        context_parts = []
        current_tokens = 0
        
        for i, doc in enumerate(docs):
            # Create the context part first
            context_part = f"""Source {i+1}:
Title: {doc['title']}
Section: {doc.get('section_title', 'N/A')}
URL: {doc['source_url']}

Content:
{doc['content']}

---
"""
            
            # Count tokens accurately
            part_tokens = self.count_tokens(context_part)
            
            if current_tokens + part_tokens > max_tokens:
                logger.info(f"Context limit reached. Including {i} of {len(docs)} documents")
                break
            
            context_parts.append(context_part)
            current_tokens += part_tokens
        
        final_context = "\n".join(context_parts)
        logger.info(f"Built context with {current_tokens} tokens from {len(context_parts)} documents")
        
        return final_context
    
    def generate_response(self, 
                         query: str, 
                         context: str, 
                         classification: Dict) -> str:
        """Generate response using Groq with retrieved context"""
        
        if not self.groq_client:
            return self._fallback_response(query, classification)
        
        # Determine response style based on classification
        priority = classification.get("priority", "Medium")
        sentiment = classification.get("sentiment", "Neutral")
        topics = classification.get("topic_tags", [])
        
        # Build system prompt
        system_prompt = f"""You are an expert Atlan support assistant. Generate helpful, accurate responses based on the provided documentation context.

RESPONSE GUIDELINES:
- Be direct and actionable
- Use the exact information from the context
- Reference specific sections when relevant
- If context doesn't fully answer the question, say so clearly
- Match the customer's urgency level (Priority: {priority})
- Be empathetic to their sentiment ({sentiment})

CONTEXT FORMAT:
- Always cite sources using [Source N] format
- Provide step-by-step guidance when possible
- Include relevant code examples from context
- End with helpful next steps

CUSTOMER CONTEXT:
- Query topics: {', '.join(topics)}
- Urgency: {priority}
- Mood: {sentiment}
"""

        user_prompt = f"""Based on the following Atlan documentation, answer this customer question:

QUESTION: {query}

DOCUMENTATION CONTEXT:
{context}

Provide a comprehensive answer that:
1. Directly addresses the question
2. Uses information from the provided sources
3. Includes [Source N] citations
4. Suggests next steps if applicable
5. Is written in a helpful, professional tone

ANSWER:"""

        try:
            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content
            logger.info("Successfully generated response using Groq")
            return answer
            
        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            return self._fallback_response(query, classification)
    
    def _fallback_response(self, query: str, classification: Dict) -> str:
        """Generate fallback response when Groq is unavailable"""
        topics = classification.get("topic_tags", ["general"])
        priority = classification.get("priority", "Medium")
        
        return f"""**Documentation-Based Response**

Thank you for your {topics[0].lower()} inquiry about "{query}".

Based on your question, I recommend checking these Atlan resources:

**For {topics[0]} topics:**
- [Atlan Documentation](https://docs.atlan.com) - Comprehensive guides and tutorials
- [Developer Hub](https://developer.atlan.com) - API references and SDK documentation
- [Community Forum](https://ask.atlan.com) - Community discussions and solutions

**Priority Level:** {priority}
**Next Steps:** If you need immediate assistance with this {priority.lower()}-priority issue, please contact our support team directly.

*Note: This is a fallback response. For more detailed, context-aware answers, please ensure the RAG system is properly configured.*"""
    
    def extract_sources(self, docs: List[Dict]) -> List[Dict]:
        """Extract and format source citations"""
        
        sources = []
        seen_urls = set()
        
        for i, doc in enumerate(docs):
            url = doc["source_url"]
            if url not in seen_urls:
                seen_urls.add(url)
                
                source = {
                    "id": i + 1,
                    "title": doc["title"],
                    "url": url,
                    "section": doc.get("section", "docs"),
                    "section_title": doc.get("section_title", ""),
                    "relevance_score": round(doc.get("score", 0.0), 3)
                }
                sources.append(source)
        
        return sources
    
    def calculate_confidence(self, 
                           docs: List[Dict], 
                           query: str,
                           classification: Dict) -> float:
        """Calculate confidence score for the response with improved logic"""
        
        if not docs:
            return 0.0
        
        # Base confidence on retrieval scores
        scores = [doc.get("score", 0.0) for doc in docs if doc.get("score")]
        if not scores:
            return 0.3  # Low confidence if no scores available
        
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        
        # Adjust for number of relevant documents (sweet spot around 3-5 docs)
        doc_count = len(docs)
        if doc_count >= 3:
            doc_count_factor = min(doc_count / 5.0, 1.0)
        else:
            doc_count_factor = doc_count / 3.0
        
        # Adjust for query complexity (longer, more specific queries often get better matches)
        query_words = len(query.split())
        query_length_factor = min(query_words / 15.0, 1.0)
        
        # Adjust for topic certainty from classification
        classification_confidence = classification.get("confidence", 0.5)
        
        # Combine factors with weights
        confidence = (
            avg_score * 0.4 +           # Retrieval relevance
            max_score * 0.2 +           # Best match quality
            doc_count_factor * 0.2 +    # Document coverage
            query_length_factor * 0.1 + # Query specificity
            classification_confidence * 0.1  # Classification certainty
        )
        
        # Apply penalties
        if avg_score < 0.6:
            confidence *= 0.8  # Lower confidence for weak matches
        
        if any(topic in ["Connector", "Lineage"] for topic in classification.get("topic_tags", [])):
            confidence *= 0.9  # Slightly lower for complex technical topics
        
        return min(confidence, 0.95)  # Cap at 95%
    
    def generate_rag_response(self, 
                            ticket_data: Dict, 
                            classification: Dict) -> RAGResponse:
        """
        Generate complete RAG response for a ticket.
        
        Args:
            ticket_data: Ticket information (subject, body)
            classification: Classification results
        
        Returns:
            RAGResponse with answer, sources, and metadata
        """
        
        logger.info(f"Generating RAG response for ticket: {ticket_data.get('id', 'N/A')}")
        
        # Check if retriever is available
        if not self.retriever:
            return RAGResponse(
                answer=self._fallback_response(ticket_data['subject'], classification),
                sources=[],
                confidence=0.0,
                retrieval_count=0,
                error="Vector store not available"
            )
        
        # Build query from ticket
        query = f"{ticket_data['subject']} {ticket_data['body']}"
        
        try:
            # Retrieve relevant documents
            topic_tags = classification.get("topic_tags", [])
            
            if topic_tags:
                # Use topic-specific retrieval
                docs = self.retriever.retrieve_for_ticket_classification(topic_tags)
                logger.info(f"Retrieved {len(docs)} documents using topic-specific search")
            else:
                # Fall back to general search
                docs = self.retriever.retrieve_relevant_docs(query, top_k=6)
                logger.info(f"Retrieved {len(docs)} documents using general search")
            
            if not docs:
                return RAGResponse(
                    answer="I don't have enough information in our documentation to answer your question. I recommend contacting our support team directly for assistance.",
                    sources=[],
                    confidence=0.0,
                    retrieval_count=0,
                    error="No relevant documents found"
                )
            
            # Build context and generate response
            context = self.build_context(docs)
            answer = self.generate_response(query, context, classification)
            
            # Extract sources and calculate confidence
            sources = self.extract_sources(docs)
            confidence = self.calculate_confidence(docs, query, classification)
            
            logger.info(f"Generated response with confidence: {confidence:.2f}")
            
            return RAGResponse(
                answer=answer,
                sources=sources,
                confidence=confidence,
                retrieval_count=len(docs),
                error=None
            )
            
        except Exception as e:
            logger.error(f"RAG response generation failed: {e}")
            return RAGResponse(
                answer=self._fallback_response(ticket_data['subject'], classification),
                sources=[],
                confidence=0.0,
                retrieval_count=0,
                error=str(e)
            )

# Integration functions for the existing system
def create_rag_generator(index_name: str = "atlan-docs") -> AtlanRAGGenerator:
    """Create RAG generator instance with error handling"""
    try:
        return AtlanRAGGenerator(index_name=index_name)
    except Exception as e:
        logger.error(f"Failed to create RAG generator: {e}")
        return None

def generate_rag_response_for_ticket(ticket_data: Dict, 
                                   classification: Dict,
                                   index_name: str = "atlan-docs") -> str:
    """
    Generate RAG response for integration with existing system.
    
    This is the main function to replace placeholder responses.
    """
    
    try:
        # Check API key requirements
        api_status = {
            "pinecone": bool(config.get("PINECONE_API_KEY")),
            "groq": bool(config.get("GROQ_API_KEY"))
        }
        
        missing_keys = [k for k, v in api_status.items() if not v]
        
        if missing_keys:
            return f"""**⚠️ RAG System Configuration Required**

Missing API keys: {', '.join(missing_keys).upper()}

To enable intelligent responses from Atlan documentation:
1. Configure missing API keys in Settings
2. Build knowledge base (one-time setup)

**Immediate help:**
- [Atlan Documentation](https://docs.atlan.com)
- [Developer Hub](https://developer.atlan.com) 
- [Contact Support](https://atlan.com/contact)

**Cost estimate:** Pinecone free tier + ~$1-2 setup cost"""
        
        # Generate real RAG response
        rag_generator = create_rag_generator(index_name)
        
        if not rag_generator:
            return """**⚠️ RAG System Initialization Failed**

The documentation retrieval system couldn't initialize. Please check:
- API key configuration
- Network connectivity
- Pinecone index status

**For immediate help:**
- [Atlan Documentation](https://docs.atlan.com)
- [Contact Support](https://atlan.com/contact)"""
        
        rag_response = rag_generator.generate_rag_response(ticket_data, classification)
        
        # Format response with sources
        formatted_response = rag_response.answer
        
        if rag_response.sources:
            formatted_response += "\n\n**📚 Sources:**\n"
            for source in rag_response.sources:
                relevance = f" (relevance: {source['relevance_score']:.2f})" if source['relevance_score'] > 0 else ""
                formatted_response += f"- [{source['title']}]({source['url']}){relevance}\n"
        
        # Add confidence indicator
        if rag_response.confidence < 0.5:
            formatted_response += f"\n\n*Note: This response has moderate confidence ({rag_response.confidence:.0%}). For more specific help, please contact support.*"
        elif rag_response.error:
            formatted_response += f"\n\n*Note: Partial system error occurred. Response may be limited.*"
        
        return formatted_response
        
    except Exception as e:
        logger.error(f"RAG response generation failed: {e}")
        return f"""**⚠️ Documentation Retrieval Error**

I encountered an issue accessing the documentation database: {str(e)}

**For immediate assistance:**
- [Atlan Documentation](https://docs.atlan.com)
- [Contact Support](https://atlan.com/contact)

Try rephrasing your question or contact our support team directly."""

# HuggingFace Alternative (for cost reduction)
def generate_rag_response_with_free_embeddings(ticket_data: Dict, 
                                              classification: Dict) -> str:
    """
    Alternative implementation using free HuggingFace embeddings instead of OpenAI.
    This reduces costs significantly but requires more setup.
    """
    
    # Note: This would require implementing HuggingFace embedding integration
    # in the vector_store.py file as an alternative to OpenAI
    
    return """**🔧 Free Embedding Alternative**

To reduce costs, you can use HuggingFace embeddings instead of OpenAI:

**Setup:**
1. Replace OpenAI embeddings with `sentence-transformers/all-MiniLM-L6-v2`
2. Modify vector_store.py to use HuggingFace models
3. Keep Groq for text generation

**Cost comparison:**
- OpenAI: ~$1-2 setup + $0.10/M tokens
- HuggingFace: Free embeddings + compute costs

This feature is planned for the next release."""

# Batch processing for initial setup
async def build_knowledge_base_from_scratch(max_pages_per_section: int = 30):
    """
    Complete pipeline to build knowledge base from scratch.
    This is for initial setup only.
    """
    
    logger.info("Starting complete knowledge base build...")
    
    try:
        from app.services.web_scraper import scrape_atlan_docs
        from app.services.vector_store import build_vector_index
        
        # Step 1: Scrape documentation
        logger.info("Step 1: Scraping Atlan documentation...")
        docs = await scrape_atlan_docs(max_pages_per_section=max_pages_per_section)
        
        if not docs:
            raise ValueError("No documents scraped")
        
        logger.info(f"Successfully scraped {len(docs)} documents")
        
        # Step 2: Build vector index
        logger.info("Step 2: Building vector index...")
        vector_store = await build_vector_index(docs)
        
        # Step 3: Verify setup
        stats = vector_store.get_index_stats()
        logger.info(f"Knowledge base build complete! Index stats: {stats}")
        
        return vector_store
        
    except Exception as e:
        logger.error(f"Knowledge base build failed: {e}")
        raise

# CLI for testing
if __name__ == "__main__":
    import asyncio
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    async def test_rag():
        # Test the RAG system
        ticket_data = {
            "subject": "How to connect Snowflake to Atlan",
            "body": "I need help setting up a Snowflake connection. What permissions do I need?"
        }
        
        classification = {
            "topic_tags": ["How-to", "Connector"],
            "priority": "Medium",
            "sentiment": "Curious",
            "confidence": 0.8
        }
        
        response = generate_rag_response_for_ticket(ticket_data, classification)
        print("Generated Response:")
        print(response)
    
    asyncio.run(test_rag())