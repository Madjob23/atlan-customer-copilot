# 🎧 Atlan Customer Support Copilot

An intelligent AI-powered customer support system that automatically classifies support tickets and provides contextual responses using Retrieval-Augmented Generation (RAG) from Atlan's documentation.

## 🏗️ Architecture Overview

This project implements a sophisticated AI pipeline with the following major design decisions:

### 1. **Hybrid Classification & RAG Pipeline**
- **Multi-stage workflow**: Classification → RAG Decision → Response Generation
- **Topic-aware retrieval**: Uses classification results to focus document search
- **Fallback mechanisms**: Graceful degradation when APIs are unavailable

### 2. **Cost-Optimized Embedding Strategy**
- **Pinecone Inference API**: Uses Pinecone's native embeddings (llama-text-embed-v2) instead of OpenAI
- **Estimated cost**: ~$1-2 setup cost vs $50+ with OpenAI embeddings
- **Trade-off**: Slightly lower embedding quality for significant cost savings

### 3. **Modular Service Architecture**
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit UI  │───▶│  Classification  │───▶│  RAG Pipeline   │
│                 │    │     Service      │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   Groq Client   │    │  Vector Store   │
                       │ (Classification)│    │   (Pinecone)    │
                       └─────────────────┘    └─────────────────┘
                                                       │
                                                       ▼
                                            ┌─────────────────┐
                                            │  Web Scraper    │
                                            │ (Documentation) │
                                            └─────────────────┘
```

### 4. **Smart Document Processing**
- **Hierarchical chunking**: Preserves document structure by splitting on headers first
- **Overlapping chunks**: 200-token overlap prevents context loss at boundaries
- **Token-aware processing**: Uses tiktoken for accurate token counting (critical for embedding costs)

### 5. **Production-Ready Features**
- **Environment isolation**: Configuration only from `.env` file, ignores system environment
- **Async processing**: Non-blocking document scraping and embedding generation  
- **Rate limiting**: Built-in delays and batch processing to respect API limits
- **Error handling**: Comprehensive fallbacks for each component

## 🚀 Quick Setup & Local Development

### Prerequisites
- Python 3.8+
- Git

### 1. Clone and Install
```bash
# Clone repository
git clone <your-repo-url>
cd customer-support-copilot

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration Setup
Create a `.env` file in the project root:

```bash
# Required for AI classification
GROQ_API_KEY=your_groq_api_key_here

# Required for RAG functionality  
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1

# Optional: OpenAI fallback (if you prefer OpenAI over Pinecone embeddings)
OPENAI_API_KEY=your_openai_api_key_here
```

**Where to get API keys:**
- **Groq**: [console.groq.com](https://console.groq.com) (Free tier available)
- **Pinecone**: [pinecone.io](https://pinecone.io) (Free tier: 1 index, 100K vectors)

### 3. Run the Application
```bash
# Start the Streamlit application
streamlit run streamlit_app.py

# The app will open at http://localhost:8501
```

### 4. First-Time Setup (In the UI)
1. **Configure APIs**: Check the "Setup & Configuration" tab to verify API keys
2. **Build Knowledge Base**: Click "Build Knowledge Base" (takes 10-15 minutes)
3. **Test Classification**: Try the "Interactive Agent" tab with sample tickets

## 📊 Features & Capabilities

### 🤖 Interactive AI Agent
- **Real-time ticket classification**: Analyzes topic, sentiment, priority, and confidence
- **Intelligent routing**: Decides between RAG responses vs. team routing
- **Example-driven interface**: Pre-populated examples for common scenarios

### 📈 Analytics Dashboard  
- **Bulk ticket processing**: Analyze multiple tickets simultaneously
- **Classification metrics**: Success rates, confidence scores, error tracking
- **Interactive visualizations**: Topic distribution, priority vs. sentiment heatmaps
- **Advanced filtering**: Filter by topic, priority, sentiment

### 🔧 RAG System (Optional)
- **Documentation scraping**: Automatically scrapes docs.atlan.com and developer.atlan.com
- **Smart retrieval**: Topic-aware document search for relevant responses
- **Source citations**: All responses include source links and relevance scores
- **Confidence scoring**: Multi-factor confidence calculation for response quality

### 📚 Knowledge Base Management
- **One-click setup**: Automated scraping and indexing of Atlan documentation
- **Incremental updates**: Re-scraping capabilities for keeping docs current
- **Index statistics**: Monitor vector database size and health

## 🔬 Technical Deep Dive

### Classification Pipeline
The system uses a multi-step classification approach:

1. **Text Analysis**: Combines ticket subject and body for comprehensive context
2. **Topic Detection**: Identifies up to 2 topics from: How-to, Product, Connector, Lineage, API/SDK, SSO, Glossary
3. **Sentiment Analysis**: Determines customer sentiment: Frustrated, Curious, Angry, Neutral
4. **Priority Assessment**: Assigns priority based on urgency indicators: High, Medium, Low
5. **RAG Decision**: Automatically decides if ticket should use RAG or be routed to teams

### RAG Implementation Details
```python
# Key design choices in RAG pipeline:

# 1. Topic-aware retrieval
def retrieve_for_ticket_classification(self, ticket_topics: List[str]):
    topic_queries = {
        "How-to": "how to setup configure guide tutorial",
        "API/SDK": "api endpoint authentication sdk python",
        # ... specialized queries for each topic
    }

# 2. Context building with token limits
def build_context(self, docs: List[Dict], max_tokens: int = 3000):
    # Accurate token counting prevents costly API overages
    current_tokens = 0
    for doc in docs:
        part_tokens = self.count_tokens(context_part)
        if current_tokens + part_tokens > max_tokens:
            break

# 3. Multi-factor confidence scoring
def calculate_confidence(self, docs, query, classification):
    confidence = (
        avg_score * 0.4 +           # Retrieval relevance
        max_score * 0.2 +           # Best match quality  
        doc_count_factor * 0.2 +    # Document coverage
        query_length_factor * 0.1 + # Query specificity
        classification_confidence * 0.1  # Classification certainty
    )
```

### Performance Optimizations
- **Caching**: Streamlit caching prevents re-classification of same tickets
- **Batch processing**: Embedding generation in configurable batches (default: 96)
- **Rate limiting**: Built-in delays between API calls
- **Async operations**: Non-blocking I/O for scraping and processing

## 💰 Cost Analysis & Trade-offs

### Current Implementation Costs (Monthly)
- **Groq API**: ~$0.10-0.50 for classification (very cost-effective)
- **Pinecone**: Free tier supports up to 100K vectors (sufficient for documentation)
- **Total estimated**: $0.10-0.50/month for moderate usage

### Alternative Approaches Considered
| Approach | Embedding Cost | LLM Cost | Setup Complexity | Accuracy |
|----------|---------------|----------|------------------|----------|
| **Current: Pinecone + Groq** | Free | $0.10/M tokens | Medium | High |
| OpenAI + Groq | $0.10/M tokens | $0.10/M tokens | Low | Highest |
| HuggingFace + Groq | Free | $0.10/M tokens | High | Medium |
| Local models | Free | Free | Very High | Variable |

**Why we chose Pinecone + Groq:**
1. **Cost efficiency**: Minimal ongoing costs
2. **Reliability**: Managed services vs. self-hosting
3. **Performance**: Good balance of speed and accuracy
4. **Scalability**: Easy to scale up without infrastructure concerns

## 🔧 Development & Customization

### Adding New Topics
1. **Update schemas**: Add to `TopicTag` enum in `app/models/schemas.py`
2. **Update classification**: Add topic keywords to `_mock_classify()` in `groq_client.py`
3. **Update RAG mapping**: Add topic query in `retrieve_for_ticket_classification()`

### Extending Data Sources
```python
# Add new documentation sources in web_scraper.py
self.base_urls = {
    "docs": "https://docs.atlan.com",
    "developer": "https://developer.atlan.com", 
    "help": "https://help.atlan.com",  # Add new source
}
```

### Custom Response Templates
Modify response generation in `rag_generator.py`:
```python
def generate_response(self, query: str, context: str, classification: Dict):
    # Customize based on your organization's tone and requirements
    system_prompt = f"""You are a helpful Atlan support assistant.
    Always be professional and provide actionable guidance.
    Priority: {classification.get('priority')}
    Customer sentiment: {classification.get('sentiment')}
    """
```

## 🚨 Troubleshooting Guide

### Common Issues

**1. "No tickets loaded"**
```bash
# Check if sample data exists
ls -la data/sample_tickets.json

# If missing, create sample data
mkdir -p data
echo '[{"id": "TEST-1", "subject": "Test", "body": "Test ticket"}]' > data/sample_tickets.json
```

**2. "Classification failed: API key not found"**
```bash
# Check .env file exists and has correct format
cat .env | grep GROQ_API_KEY

# Verify no spaces around = sign
GROQ_API_KEY=your_key_here
```

**3. "Vector store not available"**
```bash
# Check Pinecone configuration
python -c "from app.services.vector_store import test_pinecone_inference; test_pinecone_inference()"
```

**4. Knowledge base build fails**
- **Issue**: Scraping timeouts or rate limits
- **Solution**: Reduce `max_pages_per_section` parameter in UI
- **Alternative**: Check network connectivity and try again

**5. Low classification confidence**
- **Cause**: Vague or very short ticket descriptions
- **Solution**: Tickets with more context (>20 words) get better classifications

### Performance Tuning

**For large-scale usage:**
```python
# Adjust these parameters in vector_store.py
self.embedding_batch_size = 96    # Reduce if hitting rate limits
self.embedding_delay = 1.0        # Increase for stricter rate limiting

# In text_processor.py
chunk_size: int = 1000           # Smaller chunks = more precise retrieval
chunk_overlap: int = 200         # More overlap = better context preservation
```

## 📈 Production Deployment

### Environment Variables for Production
```bash
# Production .env configuration
GROQ_API_KEY=prod_groq_key
PINECONE_API_KEY=prod_pinecone_key
PINECONE_ENVIRONMENT=us-east-1

# Optional performance tuning
PINECONE_BATCH_SIZE=50
EMBEDDING_DELAY=2.0
MAX_CONTEXT_TOKENS=3000
```

### Docker Deployment (Optional)
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Scaling Considerations
- **Rate limits**: Groq (600 requests/min), Pinecone (varies by plan)
- **Memory usage**: ~100MB base + ~1MB per 1000 document chunks
- **Storage**: Vector index grows ~4KB per document chunk

## 🔮 Future Enhancements

### Planned Features
- **Multi-language support**: Extend classification to non-English tickets
- **Advanced analytics**: Customer satisfaction correlation with response types
- **Integration APIs**: Direct integration with Zendesk, Intercom, etc.
- **Custom knowledge bases**: Support for company-specific documentation
- **A/B testing**: Compare different response strategies

### Contributing
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/atlan-customer-copilot/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/atlan-customer-copilot/discussions)
- **Email**: support@yourcompany.com

---

**Built with ❤️ for the Atlan community**