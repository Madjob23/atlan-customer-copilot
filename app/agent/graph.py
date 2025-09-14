from app.models.schemas import Ticket
from app.services.groq_client import GroqClient

def classify_single_ticket(ticket_data: dict) -> dict:
    """
    Classify a single ticket using simplified approach.
    
    Args:
        ticket_data: Dictionary with 'id', 'subject', 'body'
    
    Returns:
        Dictionary with ticket and classification results
    """
    try:
        # Create ticket object
        ticket = Ticket(**ticket_data)
        
        # Initialize Groq client
        client = GroqClient()
        
        # Perform classification
        classification_result = client.classify_ticket(ticket)
        
        if "error" in classification_result:
            return {
                "ticket": ticket_data,
                "classification": None,
                "should_use_rag": False,
                "error": classification_result["error"]
            }
        
        # Determine if RAG is needed based on topic
        rag_topics = {"How-to", "Product", "API/SDK", "SSO"}
        should_use_rag = bool(
            set(classification_result["topic_tags"]) & rag_topics
        )
        
        return {
            "ticket": ticket_data,
            "classification": classification_result,
            "should_use_rag": should_use_rag,
            "error": None
        }
        
    except Exception as e:
        return {
            "ticket": ticket_data,
            "classification": None,
            "should_use_rag": False,
            "error": f"Classification failed: {str(e)}"
        }

def classify_multiple_tickets(tickets_data: list) -> list:
    """
    Classify multiple tickets sequentially.
    
    Args:
        tickets_data: List of ticket dictionaries
    
    Returns:
        List of classification results
    """
    results = []
    
    for ticket_data in tickets_data:
        result = classify_single_ticket(ticket_data)
        results.append(result)
    
    return results