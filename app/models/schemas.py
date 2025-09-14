from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class TopicTag(str, Enum):
    HOW_TO = "How-to"
    PRODUCT = "Product"
    CONNECTOR = "Connector"
    LINEAGE = "Lineage"
    API_SDK = "API/SDK"
    SSO = "SSO"
    GLOSSARY = "Glossary"

class Sentiment(str, Enum):
    FRUSTRATED = "Frustrated"
    CURIOUS = "Curious"
    ANGRY = "Angry"
    NEUTRAL = "Neutral"

class Priority(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

class Ticket(BaseModel):
    id: str
    subject: str
    body: str

class TicketClassification(BaseModel):
    topic_tags: List[TopicTag] = Field(max_items=2)
    sentiment: Sentiment
    priority: Priority
    reasoning: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)