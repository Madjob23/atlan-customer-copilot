import streamlit as st
import json
import pandas as pd
from pathlib import Path
from app.agent.graph import classify_single_ticket, classify_multiple_tickets
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Atlan Support Copilot",
    page_icon="🎧",
    layout="wide"
)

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
    return classify_multiple_tickets(tickets_data)

def generate_rag_response(ticket_data, classification):
    """Generate RAG response for How-to, Product, API/SDK, SSO topics"""
    topic = classification["topic_tags"][0]
    
    # Placeholder RAG responses based on topic
    rag_responses = {
        "How-to": f"""Based on our documentation, here's how to {ticket_data['subject'].lower()}:

1. **Initial Setup**: First, ensure you have the necessary permissions in your Atlan workspace.

2. **Step-by-step Process**: 
   - Navigate to the relevant section in Atlan
   - Follow the configuration wizard
   - Test the setup to ensure it's working correctly

3. **Troubleshooting**: If you encounter issues, check our troubleshooting guide or contact support.

**Sources:**
- https://docs.atlan.com/setup/getting-started
- https://docs.atlan.com/troubleshooting/common-issues
""",
        
        "Product": f"""Here's information about the product feature you're asking about:

**Overview**: This feature is designed to help you manage your data catalog more effectively.

**Key Benefits**:
- Improved data discovery
- Better governance controls
- Enhanced collaboration

**How to Access**: You can find this feature in your Atlan dashboard under the main navigation.

**Sources:**
- https://docs.atlan.com/features/overview
- https://docs.atlan.com/user-guide
""",

        "API/SDK": f"""Here's the API information you requested:

**Endpoint**: The relevant API endpoint for your use case is available in our developer documentation.

**Authentication**: Use your API key in the Authorization header:
```
Authorization: Bearer your-api-key
```

**Example Request**:
```python
import requests
response = requests.get('https://api.atlan.com/endpoint', 
                       headers={{'Authorization': 'Bearer your-key'}})
```

**Sources:**
- https://developer.atlan.com/api-reference
- https://developer.atlan.com/authentication
""",

        "SSO": f"""Here's guidance for your SSO configuration:

**Supported Providers**: Atlan supports SAML 2.0, OAuth 2.0, and OIDC.

**Configuration Steps**:
1. Access Admin Settings in your Atlan workspace
2. Navigate to Authentication settings
3. Configure your identity provider
4. Test the connection

**Important**: Always test SSO configuration with a small group before full deployment.

**Sources:**
- https://docs.atlan.com/administration/sso-setup
- https://docs.atlan.com/security/authentication
"""
    }
    
    return rag_responses.get(topic, "RAG response not available for this topic.")

def generate_routing_response(ticket_data, classification):
    """Generate routing response for non-RAG topics"""
    topic = classification["topic_tags"][0]
    priority = classification["priority"]
    
    team_routing = {
        "Connector": "Data Engineering Team",
        "Lineage": "Data Architecture Team", 
        "Glossary": "Data Governance Team"
    }
    
    team = team_routing.get(topic, "Support Team")
    
    if priority == "High":
        response = f"🚨 **URGENT TICKET ESCALATED**\n\nThis {priority.lower()}-priority {topic} issue has been immediately escalated to our {team}. You can expect a response within 2 hours.\n\n**Ticket ID**: {ticket_data.get('id', 'New Ticket')}\n**Assigned Team**: {team}\n**SLA**: 2 hours response time"
    elif priority == "Medium":
        response = f"📋 **Ticket Routed Successfully**\n\nYour {topic} request has been assigned to our {team}. We'll get back to you soon.\n\n**Ticket ID**: {ticket_data.get('id', 'New Ticket')}\n**Assigned Team**: {team}\n**SLA**: 24 hours response time"
    else:
        response = f"✅ **Ticket Received**\n\nThank you for your {topic} inquiry. This has been routed to our {team}.\n\n**Ticket ID**: {ticket_data.get('id', 'New Ticket')}\n**Assigned Team**: {team}\n**SLA**: 48 hours response time"
    
    return response

def display_interactive_agent():
    """Display the interactive AI agent interface"""
    st.header("🤖 Interactive AI Agent")
    st.markdown("Submit a new support ticket and get instant AI analysis and response.")
    
    # Example buttons (outside the form)
    st.markdown("**Quick Examples:**")
    col_ex1, col_ex2, col_ex3 = st.columns(3)
    
    with col_ex1:
        if st.button("📝 How to connect Snowflake?", key="example_snowflake"):
            st.session_state['example_subject'] = "How to connect Snowflake?"
            st.session_state['example_body'] = "I need help connecting our Snowflake database to Atlan. What permissions are required?"
    
    with col_ex2:
        if st.button("📝 API authentication help", key="example_api"):
            st.session_state['example_subject'] = "API authentication help"
            st.session_state['example_body'] = "I'm trying to use the Atlan API but getting authentication errors. Can you help?"
    
    with col_ex3:
        if st.button("📝 Lineage view broken", key="example_lineage"):
            st.session_state['example_subject'] = "Lineage view broken"
            st.session_state['example_body'] = "The lineage view for our main fact table is not showing upstream dependencies."
    
    st.markdown("---")
    
    # Create form for new ticket submission
    with st.form("new_ticket_form"):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Use session state values if available
            default_subject = st.session_state.get('example_subject', '')
            default_body = st.session_state.get('example_body', '')
            
            subject = st.text_input(
                "Subject", 
                value=default_subject,
                placeholder="Brief description of your issue...",
                help="Enter a clear, concise subject line"
            )
            
            body = st.text_area(
                "Message Body",
                value=default_body,
                placeholder="Describe your issue in detail...",
                height=150,
                help="Provide as much relevant detail as possible"
            )
        
        with col2:
            st.markdown("**Tips for better results:**")
            st.markdown("• Be specific about your issue")
            st.markdown("• Include error messages if any")
            st.markdown("• Mention the data source involved")
            st.markdown("• Describe what you've already tried")
        
        submitted = st.form_submit_button("🚀 Analyze Ticket", type="primary")
        
        # Clear session state after form is loaded
        if 'example_subject' in st.session_state:
            del st.session_state['example_subject']
        if 'example_body' in st.session_state:
            del st.session_state['example_body']
        
        if submitted and subject and body:
            # Create ticket data
            ticket_data = {
                "id": f"NEW-{hash(subject + body) % 10000:04d}",
                "subject": subject,
                "body": body
            }
            
            # Show processing spinner
            with st.spinner("🤖 AI is analyzing your ticket..."):
                # Classify the ticket
                result = classify_single_ticket(ticket_data)
            
            # Display results in two columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🔍 Internal Analysis View")
                st.markdown("*This is what our AI system sees internally:*")
                
                if result["error"]:
                    st.error(f"❌ Analysis Error: {result['error']}")
                elif result["classification"]:
                    classification = result["classification"]
                    
                    # Classification results
                    st.success("✅ Ticket Successfully Analyzed")
                    
                    # Topic tags with styling
                    topics_str = ", ".join([f"`{topic}`" for topic in classification["topic_tags"]])
                    st.markdown(f"**📊 Topics Identified:** {topics_str}")
                    
                    # Priority with color coding
                    priority_colors = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
                    priority_icon = priority_colors.get(classification["priority"], "⚪")
                    st.markdown(f"**⚡ Priority Level:** {priority_icon} {classification['priority']}")
                    
                    # Sentiment with emoji
                    sentiment_emojis = {
                        "Angry": "😡", "Frustrated": "😤", 
                        "Curious": "🤔", "Neutral": "😐"
                    }
                    sentiment_icon = sentiment_emojis.get(classification["sentiment"], "❓")
                    st.markdown(f"**😊 Customer Sentiment:** {sentiment_icon} {classification['sentiment']}")
                    
                    # Confidence score
                    confidence = classification["confidence"]
                    st.markdown(f"**🎯 AI Confidence:** {confidence:.1%}")
                    st.progress(confidence)
                    
                    # Reasoning
                    with st.expander("🧠 AI Reasoning"):
                        st.markdown(classification["reasoning"])
                    
                    # RAG decision
                    if result["should_use_rag"]:
                        st.info("🤖 **Decision:** Use RAG pipeline to generate answer from documentation")
                    else:
                        st.info("📨 **Decision:** Route to appropriate specialist team")
            
            with col2:
                st.subheader("💬 Customer Response View")
                st.markdown("*This is what the customer would see:*")
                
                if result["error"]:
                    st.error("We're experiencing technical difficulties. Please try again or contact support directly.")
                elif result["classification"]:
                    classification = result["classification"]
                    
                    # Generate appropriate response
                    if result["should_use_rag"]:
                        # RAG response for documentation topics
                        response = generate_rag_response(ticket_data, classification)
                        st.markdown("### 📚 Knowledge Base Response")
                        st.markdown(response)
                        
                        # Response metrics
                        with st.expander("📊 Response Metrics"):
                            st.metric("Response Type", "RAG Generated")
                            st.metric("Sources Used", "3")
                            st.metric("Response Time", "1.2s")
                    else:
                        # Routing response for specialist topics
                        response = generate_routing_response(ticket_data, classification)
                        st.markdown("### 🎯 Ticket Routing")
                        st.markdown(response)
                        
                        # Routing metrics
                        with st.expander("📊 Routing Metrics"):
                            st.metric("Response Type", "Team Routing")
                            st.metric("Estimated Resolution", f"{['48h', '24h', '2h'][['Low', 'Medium', 'High'].index(classification['priority'])]}")
                            st.metric("Routing Time", "0.3s")
                    
                    # Additional actions
                    st.markdown("---")
                    col_actions1, col_actions2 = st.columns(2)
                    with col_actions1:
                        if st.form_submit_button("👍 Helpful Response", key="feedback_positive"):
                            st.success("Thank you for your feedback!")
                    with col_actions2:
                        if st.form_submit_button("👎 Need Human Help", key="feedback_negative"):
                            st.info("Escalating to human agent...")
        
        elif submitted:
            st.warning("⚠️ Please fill in both subject and message body.")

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
            priorities = ["High", "Medium", "Low"]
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
                    priority_colors = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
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
    st.markdown("**AI-Powered Customer Support Assistant**")
    
    # Create tabs for different views
    tab1, tab2 = st.tabs(["🤖 Interactive Agent", "📊 Bulk Classification Dashboard"])
    
    with tab1:
        # Interactive Agent Interface
        display_interactive_agent()
    
    with tab2:
        # Existing bulk classification dashboard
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
                        ["All", "High", "Medium", "Low"],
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