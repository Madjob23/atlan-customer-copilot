# 🎧 Atlan Support Copilot - Phase 1

## 🚀 Quick Start (5 Minutes)

### 1. Setup Project
```bash
# Clone or create the project structure
mkdir atlan-support-copilot
cd atlan-support-copilot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Create the Data File
Create `data/sample_tickets.json` with your sample ticket data (provided in artifacts above).

### 3. Configure Environment (Optional)
```bash
# Copy environment template
cp .env.template .env

# Edit .env and add your Groq API key (optional - will use mock classifier if not provided)
# GROQ_API_KEY=your_key_here
```

### 4. Run the Dashboard
```bash
streamlit run streamlit_app.py
```

The dashboard will open at `http://localhost:8501`

## ✨ What You'll See

### **Dashboard Features:**
- **📊 Classification Metrics**: Total tickets, success rate, average confidence
- **📈 Visualization Charts**: Topic distribution, Priority vs Sentiment heatmap  
- **🎫 Interactive Ticket Cards**: Expandable cards showing full classification details
- **🔍 Smart Filtering**: Filter by priority, sentiment, or topic
- **🤖 AI Classification**: Each ticket gets classified with:
  - **Topic Tags**: How-to, Product, Connector, Lineage, API/SDK, SSO, etc.
  - **Sentiment**: Frustrated, Curious, Angry, Neutral
  - **Priority**: P0 (High), P1 (Medium), P2 (Low)
  - **Reasoning**: AI explanation of classification decisions
  - **Confidence Score**: How confident the AI is (0-100%)

### **Sample Classifications You'll See:**
- **TICKET-245** (Snowflake connection): `Connector` + `Frustrated` + `P0`
- **TICKET-253** (Lineage issue): `Lineage` + `Angry` + `P0` 
- **TICKET-270** (Urgent crawler failure): `Connector` + `Frustrated` + `P0`
- **TICKET-251** (Visual Query Builder): `How-to` + `Curious` + `P2`

## 🛠️ Tech Stack Used

- **Frontend**: Streamlit (dashboard + visualizations)
- **AI Framework**: LangGraph (stateful AI workflows)  
- **LLM**: Groq API (with mock fallback)
- **Data Models**: Pydantic (type safety)
- **Charts**: Plotly (interactive visualizations)

## 🔄 Development Notes

### **Current Implementation:**
✅ Loads 30 sample tickets automatically
✅ LangGraph-based classification workflow  
✅ Beautiful Streamlit dashboard with filtering
✅ Mock classifier fallback (no API key needed)
✅ Caching for performance
✅ Error handling and validation

### **Next Steps (Phase 2):**
- [ ] Add RAG pipeline for intelligent responses
- [ ] Implement interactive agent interface  
- [ ] Add knowledge base scraping
- [ ] Integrate Pinecone vector storage

## 🚨 Troubleshooting

### **Common Issues:**

1. **"No tickets loaded"**: Check that `data/sample_tickets.json` exists
2. **"Using mock classifier"**: Normal if no GROQ_API_KEY provided
3. **Import errors**: Run `pip install -r requirements.txt`
4. **Port in use**: Try `streamlit run streamlit_app.py --server.port 8502`

### **Mock vs Real Classification:**
- **Without API key**: Uses rule-based classification (still quite good!)
- **With Groq API key**: Uses actual Groq AI for classification

## 🎯 Success Criteria

After running this, you should see:
- ✅ All 30 tickets loaded and classified
- ✅ Classification metrics showing 90%+ success rate  
- ✅ Interactive charts showing topic/sentiment distribution
- ✅ Expandable ticket cards with full classification details
- ✅ Working filters for priority/sentiment/topic
- ✅ Reasonable classifications (even with mock classifier)

This gives you a solid foundation for Phase 2 (RAG + interactive agent)!