# 🎧 Support Copilot - Simplified

A streamlined AI-powered customer support ticket classifier for Atlan.

## ✨ What's New (Simplified Version)
- **Removed LangGraph complexity** - Simple direct classification
- **Minimal dependencies** - Only essential packages  
- **Cleaner UI** - Focused on core functionality
- **Better error handling** - Graceful fallbacks
- **Faster startup** - Reduced overhead

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Use simplified requirements
pip install -r requirements_simple.txt
```

### 2. Run the App
```bash
# Simple version
streamlit run simple_app.py

# Or original version  
streamlit run streamlit_app.py
```

### 3. Optional: Add Groq API Key
- Get your key from https://console.groq.com/
- Enter it in the sidebar
- Or set environment variable: `GROQ_API_KEY=your_key`

## 📁 Project Structure
```
simple_app.py                 # Simplified Streamlit app
app/
  models/simple_schemas.py    # Simplified data models
  services/simple_client.py   # Simplified Groq client
data/
  sample_tickets.json         # Sample ticket data
```

## 🔄 Differences: Simple vs Original

| Feature | Simple Version | Original Version |
|---------|---------------|------------------|
| Dependencies | 5 packages | 50+ packages |
| LangGraph | ❌ Removed | ✅ Complex workflow |
| Async/Await | ❌ Simplified | ✅ Full async |
| UI Styling | ❌ Basic | ✅ Custom CSS |
| Caching | ✅ Simple | ✅ Advanced |
| Error Handling | ✅ Basic | ✅ Comprehensive |

## 🎯 Features

### Core Functionality
- **AI Classification**: Topic, sentiment, priority detection
- **Visual Dashboard**: Charts and metrics
- **Interactive Filtering**: Filter by priority/sentiment  
- **Mock Fallback**: Works without API key
- **Progress Tracking**: Real-time classification progress

### Classification Results
- **Topics**: How-to, Product, Connector, Lineage, API/SDK, SSO, Glossary
- **Sentiment**: Frustrated, Curious, Angry, Neutral
- **Priority**: High, Medium, Low
- **Confidence**: 0-100% accuracy score
- **Reasoning**: AI explanation

## 🛠️ Technical Details

### Simple Architecture
```
simple_app.py -> simple_client.py -> Groq API
                                  -> Mock Classifier (fallback)
```

### Data Flow
1. Load tickets from JSON
2. Classify each ticket (with progress bar)
3. Display metrics and charts
4. Show filterable ticket cards
5. Cache results for 5 minutes

## 🚦 Usage

1. **Start the app**: `streamlit run simple_app.py`
2. **Add API key** (optional): Enter in sidebar
3. **View results**: Automatic classification of all tickets
4. **Filter tickets**: Use dropdowns to filter results
5. **Explore details**: Click ticket cards to see full classification

The simplified version gives you 80% of the functionality with 20% of the complexity!
