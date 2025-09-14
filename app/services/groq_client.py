import os
import json
import asyncio
from typing import Dict, Any, Optional
from groq import Groq
from app.models.schemas import Ticket, TicketClassification

class GroqClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=self.api_key)
    
    async def classify_ticket(self, ticket: Ticket) -> Dict[str, Any]:
        """
        Classify a support ticket using Groq.
        Returns classification data that matches TicketClassification schema.
        """
        
        prompt = f"""
You are an expert customer support agent classifier. Analyze this support ticket and provide a JSON classification.

TICKET:
Subject: {ticket.subject}
Body: {ticket.body}

CLASSIFICATION RULES:
1. Topic Tags (1-3 tags): How-to, Product, Connector, Lineage, API/SDK, SSO, Glossary, Best-practices, Sensitive-data
2. Sentiment: Frustrated, Curious, Angry, Neutral
3. Priority: P0 (urgent/blocking), P1 (important), P2 (normal)

Respond ONLY with valid JSON matching this schema:
{{
    "topic_tags": ["tag1", "tag2"],
    "sentiment": "sentiment",
    "priority": "priority",
    "reasoning": "brief explanation",
    "confidence": 0.85
}}
"""

        try:
            # Run the synchronous Groq call in executor for async compatibility
            loop = asyncio.get_event_loop()
            completion = await loop.run_in_executor(
                None,
                lambda: self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a precise ticket classifier. Always respond with valid JSON only."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    model="llama-3.3-70b-versatile",
                    temperature=0.1,
                    max_tokens=500
                )
            )
            
            content = completion.choices[0].message.content
            
            # Parse JSON response
            try:
                classification_data = json.loads(content)
                TicketClassification(**classification_data)
                return classification_data
            except (json.JSONDecodeError, ValueError) as e:
                return {
                    "error": f"Failed to parse classification: {str(e)}",
                    "raw_response": content
                }
                
        except Exception as e:
            return {"error": f"Groq API error: {str(e)}"}

    def is_configured(self) -> bool:
        """Check if Groq API is properly configured"""
        return bool(self.api_key)


# Fallback classifier for development/testing
class MockGroqClient(GroqClient):
    """
    Mock classifier for development when Groq API is not available.
    Uses rule-based classification.
    """
    
    async def classify_ticket(self, ticket: Ticket) -> Dict[str, Any]:
        """Rule-based classification fallback"""
        
        subject_lower = ticket.subject.lower()
        body_lower = ticket.body.lower()
        text = f"{subject_lower} {body_lower}"
        
        # Topic classification
        topics = []
        if any(word in text for word in ["api", "sdk", "programmatic", "endpoint", "curl", "python"]):
            topics.append("API/SDK")
        if any(word in text for word in ["sso", "saml", "authentication", "login", "okta"]):
            topics.append("SSO")
        if any(word in text for word in ["lineage", "upstream", "downstream", "data flow"]):
            topics.append("Lineage")
        if any(word in text for word in ["connector", "connection", "snowflake", "redshift", "database"]):
            topics.append("Connector")
        if any(word in text for word in ["glossary", "terms", "business glossary"]):
            topics.append("Glossary")
        if any(word in text for word in ["how to", "tutorial", "guide", "help"]):
            topics.append("How-to")
        if any(word in text for word in ["pii", "sensitive", "security", "permissions", "rbac"]):
            topics.append("Sensitive-data")
        if any(word in text for word in ["best practices", "hygiene", "scale", "rollout"]):
            topics.append("Best-practices")
        
        if not topics:
            topics.append("Product")
        
        # Sentiment classification
        if any(word in text for word in ["infuriating", "angry", "frustrated", "horrible"]):
            sentiment = "Angry"
        elif any(word in text for word in ["urgent", "critical", "blocked", "asap", "huge problem"]):
            sentiment = "Frustrated"  
        elif any(word in text for word in ["new to", "trying to understand", "question"]):
            sentiment = "Curious"
        else:
            sentiment = "Neutral"
            
        # Priority classification
        if any(word in text for word in ["urgent", "critical", "blocked", "asap", "huge problem"]):
            priority = "P0"
        elif any(word in text for word in ["important", "needed", "major", "entire team"]):
            priority = "P1"
        else:
            priority = "P2"
            
        return {
            "topic_tags": topics[:2],  # Limit to 2 tags
            "sentiment": sentiment,
            "priority": priority,
            "reasoning": f"Mock classification based on keywords: {', '.join(topics[:2])}",
            "confidence": 0.7
        }