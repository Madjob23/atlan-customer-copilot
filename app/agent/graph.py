from langgraph.graph import StateGraph, END, START
from app.models.schemas import AgentState, Ticket, TicketClassification
from app.services.groq_client import GroqClient, MockGroqClient
import os
import asyncio

# Classification node
async def classify_ticket_node(state: AgentState) -> AgentState:
    """
    Classify the ticket using Groq API.
    This is our main classification node in the LangGraph workflow.
    """
    try:
        # Create ticket object
        ticket = Ticket(**state["ticket"])
        
        # Initialize Groq client (fallback to mock if no API key)
        if os.getenv("GROQ_API_KEY"):
            client = GroqClient()
        else:
            print("⚠️ No GROQ_API_KEY found, using mock classifier")
            client = MockGroqClient()
        
        # Perform classification
        classification_result = await client.classify_ticket(ticket)
        
        if "error" in classification_result:
            return {
                **state,
                "classification": None,
                "should_use_rag": False,
                "error": classification_result["error"]
            }
        
        # Determine if RAG is needed based on topic
        rag_topics = {"How-to", "Product", "Best-practices", "API/SDK", "SSO"}
        should_use_rag = bool(
            set(classification_result["topic_tags"]) & rag_topics
        )
        
        return {
            **state,
            "classification": classification_result,
            "should_use_rag": should_use_rag,
            "error": None
        }
        
    except Exception as e:
        return {
            **state,
            "classification": None,
            "should_use_rag": False,
            "error": f"Classification failed: {str(e)}"
        }

def build_classification_graph():
    """
    Build a simple LangGraph workflow for ticket classification.
    For now, this is just a single node, but we can expand it later.
    """
    
    # Create the state graph
    graph = StateGraph(AgentState)
    
    # Add the classification node
    graph.add_node("classify", classify_ticket_node)
    
    # Define the flow: START → classify → END
    graph.add_edge(START, "classify")
    graph.add_edge("classify", END)
    
    # Compile the graph
    return graph.compile()

# Utility function to classify a single ticket
async def classify_single_ticket(ticket_data: dict) -> dict:
    """
    Classify a single ticket using the LangGraph workflow.
    
    Args:
        ticket_data: Dictionary with 'id', 'subject', 'body'
    
    Returns:
        Dictionary with ticket and classification results
    """
    
    # Initialize the agent
    agent = build_classification_graph()
    
    # Create initial state
    initial_state = {
        "ticket": ticket_data,
        "classification": None,
        "should_use_rag": False,
        "response": None,
        "error": None
    }
    
    # Run the agent
    result = await agent.ainvoke(initial_state)
    
    return {
        "ticket": ticket_data,
        "classification": result["classification"],
        "should_use_rag": result["should_use_rag"],
        "error": result["error"]
    }

# Batch processing function
async def classify_multiple_tickets(tickets_data: list) -> list:
    """
    Classify multiple tickets concurrently using the LangGraph workflow.
    
    Args:
        tickets_data: List of ticket dictionaries
    
    Returns:
        List of classification results
    """
    
    # Create tasks for concurrent processing
    tasks = [
        classify_single_ticket(ticket_data) 
        for ticket_data in tickets_data
    ]
    
    # Run all classifications concurrently
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle any exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            processed_results.append({
                "ticket": tickets_data[i],
                "classification": None,
                "should_use_rag": False,
                "error": f"Processing failed: {str(result)}"
            })
        else:
            processed_results.append(result)
    
    return processed_results