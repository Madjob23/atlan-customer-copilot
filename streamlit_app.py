import streamlit as st
import json
import asyncio
import pandas as pd
from pathlib import Path
from app.agent.graph import classify_multiple_tickets
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Atlan Support Copilot",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .ticket-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .priority-p0 { border-left-color: #ff4444; }
    .priority-p1 { border-left-color: #ffaa00; }
    .priority-p2 { border-left-color: #00aa00; }
    .sentiment-angry { background-color: #ffe6e6; }
    .sentiment-frustrated { background-color: #fff2e6; }
    .sentiment-curious { background-color: #e6f3ff; }
    .sentiment-neutral { background-color: #f9f9f9; }
</style>
""", unsafe_allow_html=True)

def load_sample_tickets():
    """Load sample tickets from JSON file"""
    tickets_path = Path("data/sample_tickets.json")
    
    if not tickets_path.exists():
        st.error(f"Sample tickets file not found at {tickets_path}")
        st.info("Please create the data/sample_tickets.json file with your ticket data")
        return []
    
    try:
        with open(tickets_path, 'r') as f:
            tickets = json.load(f)
        return tickets
    except Exception as e:
        st.error(f"Error loading tickets: {str(e)}")
        return []

@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_cached_classifications(tickets_data):
    """Cache classifications to avoid re-processing"""
    return asyncio.run(classify_multiple_tickets(tickets_data))

def display_classification_metrics(results):
    """Display overall classification metrics"""
    
    if not results:
        return
        
    # Filter successful classifications
    successful = [r for r in results if r["classification"] is not None]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Tickets", len(results))
    
    with col2:
        st.metric("Successfully Classified", len(successful))
        
    with col3:
        errors = len([r for r in results if r["error"] is not None])
        st.metric("Errors", errors)
        
    with col4:
        if successful:
            avg_confidence = sum(r["classification"]["confidence"] for r in successful) / len(successful)
            st.metric("Avg Confidence", f"{avg_confidence:.2f}")

def display_classification_charts(results):
    """Display classification visualizations"""
    
    successful = [r for r in results if r["classification"] is not None]
    
    if not successful:
        st.warning("No successful classifications to display")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Topic distribution
        topic_counts = {}
        for result in successful:
            for topic in result["classification"]["topic_tags"]:
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        if topic_counts:
            fig = px.bar(
                x=list(topic_counts.keys()),
                y=list(topic_counts.values()),
                title="Topic Distribution",
                labels={"x": "Topic", "y": "Count"}
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Priority vs Sentiment heatmap
        priority_sentiment = {}
        for result in successful:
            classification = result["classification"]
            key = (classification["priority"], classification["sentiment"])
            priority_sentiment[key] = priority_sentiment.get(key, 0) + 1
        
        if priority_sentiment:
            priorities = ["P0", "P1", "P2"]
            sentiments = ["Angry", "Frustrated", "Curious", "Neutral"]
            
            z_values = []
            for priority in priorities:
                row = []
                for sentiment in sentiments:
                    row.append(priority_sentiment.get((priority, sentiment), 0))
                z_values.append(row)
            
            fig = go.Figure(data=go.Heatmap(
                z=z_values,
                x=sentiments,
                y=priorities,
                colorscale='RdYlBu_r'
            ))
            fig.update_layout(title="Priority vs Sentiment Heatmap")
            st.plotly_chart(fig, use_container_width=True)

def display_ticket_cards(results):
    """Display individual ticket classifications as cards"""
    
    for result in results:
        ticket = result["ticket"]
        classification = result["classification"]
        error = result["error"]
        
        # Determine card styling based on priority and sentiment
        priority_class = ""
        sentiment_class = ""
        
        if classification:
            priority_class = f"priority-{classification['priority'].lower()}"
            sentiment_class = f"sentiment-{classification['sentiment'].lower()}"
        
        # Create card
        with st.expander(f"🎫 {ticket['id']}: {ticket['subject']}", expanded=False):
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown(f"**Subject:** {ticket['subject']}")
                st.markdown(f"**Body:** {ticket['body'][:200]}{'...' if len(ticket['body']) > 200 else ''}")
                
                if st.button(f"Show full body", key=f"body_{ticket['id']}"):
                    st.text_area("Full Body", ticket['body'], height=100, key=f"full_body_{ticket['id']}")
            
            with col2:
                if error:
                    st.error(f"❌ Classification Error: {error}")
                elif classification:
                    # Display classification results
                    st.success("✅ Successfully Classified")
                    
                    # Topic tags
                    topic_tags = ", ".join(classification["topic_tags"])
                    st.markdown(f"**Topics:** `{topic_tags}`")
                    
                    # Priority with color coding
                    priority_colors = {"P0": "🔴", "P1": "🟡", "P2": "🟢"}
                    priority_icon = priority_colors.get(classification["priority"], "⚪")
                    st.markdown(f"**Priority:** {priority_icon} {classification['priority']}")
                    
                    # Sentiment with emoji
                    sentiment_emojis = {
                        "Angry": "😡", "Frustrated": "😤", 
                        "Curious": "🤔", "Neutral": "😐"
                    }
                    sentiment_icon = sentiment_emojis.get(classification["sentiment"], "❓")
                    st.markdown(f"**Sentiment:** {sentiment_icon} {classification['sentiment']}")
                    
                    # Confidence score
                    confidence = classification["confidence"]
                    st.progress(confidence)
                    st.caption(f"Confidence: {confidence:.1%}")
                    
                    # Reasoning
                    with st.expander("🧠 Classification Reasoning"):
                        st.markdown(classification["reasoning"])
                    
                    # RAG indicator
                    if result.get("should_use_rag", False):
                        st.info("🤖 This ticket should use RAG for response")
                    else:
                        st.info("📨 This ticket should be routed to appropriate team")

def main():
    """Main Streamlit application"""
    
    st.title("🎧 Atlan Support Copilot")
    st.markdown("**AI-Powered Ticket Classification Dashboard**")
    
    st.sidebar.header("🛠️ Configuration")
    
    # API Configuration
    with st.sidebar.expander("API Settings"):
        groq_key = st.text_input("Groq API Key", type="password", 
                                help="Enter your Groq API key (optional - will use mock classifier if not provided)")
        if groq_key:
            import os
            os.environ["GROQ_API_KEY"] = groq_key
            st.success("✅ Groq API key configured")
        else:
            st.warning("⚠️ Using mock classifier (no API key provided)")
    
    # Load tickets
    st.sidebar.header("📂 Data Loading")
    
    if st.sidebar.button("🔄 Reload Tickets", help="Reload ticket data from file"):
        st.cache_data.clear()
    
    # Load sample tickets
    tickets_data = load_sample_tickets()
    
    if not tickets_data:
        st.error("No tickets loaded. Please check your data file.")
        return
    
    st.sidebar.success(f"✅ Loaded {len(tickets_data)} tickets")
    
    # Main content
    st.header("📊 Classification Dashboard")
    
    # Show loading spinner while processing
    with st.spinner("🤖 Classifying tickets using AI..."):
        try:
            # Get classifications (cached)
            results = get_cached_classifications(tickets_data)
            
            # Display metrics
            st.subheader("📈 Classification Metrics")
            display_classification_metrics(results)
            
            # Display charts
            st.subheader("📊 Classification Analysis")
            display_classification_charts(results)
            
            # Filter options
            st.subheader("🔍 Ticket Details")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                priority_filter = st.selectbox(
                    "Filter by Priority", 
                    ["All", "P0", "P1", "P2"],
                    key="priority_filter"
                )
            
            with col2:
                sentiment_filter = st.selectbox(
                    "Filter by Sentiment",
                    ["All", "Angry", "Frustrated", "Curious", "Neutral"],
                    key="sentiment_filter"
                )
            
            with col3:
                topic_options = ["All"] + list(set(
                    topic for r in results if r["classification"] 
                    for topic in r["classification"]["topic_tags"]
                ))
                topic_filter = st.selectbox(
                    "Filter by Topic",
                    topic_options,
                    key="topic_filter"
                )
            
            # Apply filters
            filtered_results = results.copy()
            
            if priority_filter != "All":
                filtered_results = [
                    r for r in filtered_results 
                    if r["classification"] and r["classification"]["priority"] == priority_filter
                ]
            
            if sentiment_filter != "All":
                filtered_results = [
                    r for r in filtered_results 
                    if r["classification"] and r["classification"]["sentiment"] == sentiment_filter
                ]
                
            if topic_filter != "All":
                filtered_results = [
                    r for r in filtered_results 
                    if r["classification"] and topic_filter in r["classification"]["topic_tags"]
                ]
            
            st.markdown(f"**Showing {len(filtered_results)} of {len(results)} tickets**")
            
            # Display filtered tickets
            display_ticket_cards(filtered_results)
            
        except Exception as e:
            st.error(f"❌ Error during classification: {str(e)}")
            st.exception(e)

if __name__ == "__main__":
    main()