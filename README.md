# 🎧 Atlan Support Copilot - Simplified

A streamlined AI-powered customer support ticket classifier.

## 🚀 Quick Start (2 Minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run streamlit_app.py
```

### 3. Optional: Add Groq API Key
- Get your key from https://console.groq.com/
- Enter it in the sidebar
- Or set: `GROQ_API_KEY=your_key`

## ✨ Features

### **Simplified Architecture:**
- **No LangGraph** - Direct classification for faster processing
- **5 Dependencies** - Down from 50+ packages
- **Mock Fallback** - Works without API key
- **Simple UI** - Clean, focused interface

### **Classification Results:**
- **Topics**: How-to, Product, Connector, Lineage, API/SDK, SSO, Glossary
- **Sentiment**: Frustrated, Curious, Angry, Neutral  
- **Priority**: High, Medium, Low
- **Reasoning**: AI explanation of decisions
- **Confidence**: 0-100% accuracy score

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