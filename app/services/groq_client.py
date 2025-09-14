import json
import random
from typing import Dict, Any, Optional
from app.models.schemas import Ticket, TicketClassification
from app.config import config

class GroqClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or config.groq_api_key
        
    def classify_ticket(self, ticket: Ticket) -> Dict[str, Any]:
        """Classify a support ticket using Groq API or fallback to mock"""
        
        if not self.api_key:
            return self._mock_classify(ticket)
        
        try:
            return self._groq_classify(ticket)
        except Exception as e:
            print(f"Groq API failed: {e}, using mock classifier")
            return self._mock_classify(ticket)
    
    def _groq_classify(self, ticket: Ticket) -> Dict[str, Any]:
        """Real Groq API classification"""
        try:
            from groq import Groq
            client = Groq(api_key=self.api_key)
        except ImportError:
            print("Groq package not installed, using mock classifier")
            return self._mock_classify(ticket)
        
        prompt = f"""Analyze this support ticket and return ONLY valid JSON:

Ticket: {ticket.subject} - {ticket.body}

Classify with:
- topic_tags: 1-2 from [How-to, Product, Connector, Lineage, API/SDK, SSO, Glossary]
- sentiment: [Frustrated, Curious, Angry, Neutral] 
- priority: [High, Medium, Low]
- reasoning: brief explanation
- confidence: 0.0-1.0

JSON only:"""

        try:
            completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.3-70b-versatile",
                temperature=0.1,
                max_tokens=300
            )
            
            content = completion.choices[0].message.content.strip()
            
            # Try to extract JSON if wrapped in code blocks
            if content.startswith('```'):
                lines = content.split('\n')
                json_lines = [line for line in lines if not line.startswith('```')]
                content = '\n'.join(json_lines).strip()
            
            result = json.loads(content)
            
            # Validate with pydantic
            TicketClassification(**result)
            return result
            
        except Exception as e:
            return {"error": f"Groq API error: {str(e)}"}
    
    def _mock_classify(self, ticket: Ticket) -> Dict[str, Any]:
        """Simple rule-based fallback classifier"""
        
        text = f"{ticket.subject} {ticket.body}".lower()
        
        # Topic detection
        topics = []
        if any(word in text for word in ["api", "sdk", "curl", "python", "programmatic"]):
            topics.append("API/SDK")
        elif any(word in text for word in ["sso", "saml", "auth", "login"]):
            topics.append("SSO")
        elif any(word in text for word in ["lineage", "upstream", "downstream", "flow"]):
            topics.append("Lineage")
        elif any(word in text for word in ["connector", "connection", "snowflake", "redshift"]):
            topics.append("Connector")
        elif any(word in text for word in ["glossary", "terms", "business"]):
            topics.append("Glossary")
        elif any(word in text for word in ["how to", "tutorial", "guide", "help"]):
            topics.append("How-to")
        else:
            topics.append("Product")
        
        # Sentiment detection
        if any(word in text for word in ["infuriating", "horrible", "terrible"]):
            sentiment = "Angry"
        elif any(word in text for word in ["urgent", "blocked", "critical", "huge problem"]):
            sentiment = "Frustrated"
        elif any(word in text for word in ["new to", "trying to understand", "question"]):
            sentiment = "Curious"
        else:
            sentiment = "Neutral"
        
        # Priority detection
        if any(word in text for word in ["urgent", "critical", "blocked", "asap"]):
            priority = "High"
        elif any(word in text for word in ["important", "needed", "major"]):
            priority = "Medium"
        else:
            priority = "Low"
        
        return {
            "topic_tags": topics[:2],
            "sentiment": sentiment,
            "priority": priority,
            "reasoning": f"Mock classification based on keywords: {topics[0]}",
            "confidence": round(random.uniform(0.6, 0.9), 2)
        }

    def is_configured(self) -> bool:
        """Check if Groq API is properly configured"""
        return bool(self.api_key)

