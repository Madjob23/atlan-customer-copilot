from pydantic import BaseModel, Field
from typing import List, Optional, TypedDict
from enum import Enum

class TopicTag(str, Enum):
    HOW_TO = "How-to"
    PRODUCT = "Product"
    CONNECTOR = "Connector"
    LINEAGE = "Lineage"
    API_SDK = "API/SDK"
    SSO = "SSO"
    GLOSSARY = "Glossary"
    BEST_PRACTICES = "Best-practices"
    SENSITIVE_DATA = "Sensitive-data"

class Sentiment(str, Enum):
    FRUSTRATED = "Frustrated"
    CURIOUS = "Curious"
    ANGRY = "Angry"
    NEUTRAL = "Neutral"

class Priority(str, Enum):
    P0_HIGH = "P0"
    P1_MEDIUM = "P1"
    P2_LOW = "P2"

class Ticket(BaseModel):
    id: str
    subject: str
    body: str

class TicketClassification(BaseModel):
    topic_tags: List[TopicTag] = Field(
        description="Primary topics this ticket covers",
        min_items=1,
        max_items=3
    )
    sentiment: Sentiment = Field(
        description="Emotional tone of the customer"
    )
    priority: Priority = Field(
        description="Business priority level based on urgency and impact"
    )
    reasoning: str = Field(
        description="Brief explanation of the classification decisions"
    )
    confidence: float = Field(
        description="Confidence score between 0 and 1",
        ge=0.0,
        le=1.0,
        default=0.8
    )

class ClassifiedTicket(BaseModel):
    ticket: Ticket
    classification: Optional[TicketClassification] = None
    error: Optional[str] = None

# LangGraph State
class AgentState(TypedDict):
    ticket: dict
    classification: Optional[dict]
    should_use_rag: bool
    response: Optional[str]
    error: Optional[str]