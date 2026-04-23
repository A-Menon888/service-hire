import os
import re
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from operator import add
import chromadb
from sentence_transformers import SentenceTransformer

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add]
    intent: str
    intent_confidence: float
    collected_fields: dict
    knowledge_base: str
    current_node: str
    rag_system: object
    intent_classifier: object

def load_knowledge_base(filepath="knowledge_base.md"):
    with open(filepath, "r") as f:
        return f.read()

def mock_lead_capture(name, email, platform):
    print(f"\n🎯 Lead captured: {name}, {email}, {platform}\n")

def extract_lead_fields_from_messages(messages: list[BaseMessage]) -> dict:
    conversation_text = "\n".join(
        msg.content for msg in messages if isinstance(msg.content, str)
    )
    
    name_pattern = r"(?:my name is|i'm|i am|call me|name's|it's)\s+([A-Za-z\s]+?)(?:\.|,|$|\n)"
    email_pattern = r"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})"
    platform_pattern = r"(?:platform|on|use|create on|i'm on|i use|youtube|instagram|tiktok|twitter|twitch|facebook|linkedin)\s*(?:is\s+)?([A-Za-z]+)"
    
    name_match = re.search(name_pattern, conversation_text, re.IGNORECASE)
    email_match = re.search(email_pattern, conversation_text)
    platform_match = re.search(platform_pattern, conversation_text, re.IGNORECASE)
    
    return {
        "name": name_match.group(1).strip() if name_match else None,
        "email": email_match.group(1) if email_match else None,
        "platform": platform_match.group(1).capitalize() if platform_match else None,
    }

def all_lead_fields_present(collected_fields: dict) -> bool:
    return all([
        collected_fields.get("name"),
        collected_fields.get("email"),
        collected_fields.get("platform")
    ])

def chunk_knowledge_base(kb_text: str, chunk_size: int = 300) -> list[str]:
    paragraphs = kb_text.split("\n")
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += " " + para if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = para
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

class RAGSystem:
    def __init__(self, kb_text: str, collection_name: str = "autostream"):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        self.chunks = chunk_knowledge_base(kb_text)
        print(f"[RAG] Created {len(self.chunks)} chunks from KB")
        
        for i, chunk in enumerate(self.chunks):
            embedding = self.embedding_model.encode(chunk).tolist()
            self.collection.add(
                ids=[f"chunk_{i}"],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"chunk_id": i}]
            )
    
    def retrieve(self, query: str, top_k: int = 3) -> str:
        query_embedding = self.embedding_model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        if results["documents"]:
            retrieved_chunks = results["documents"][0]
            print(f"[RAG] Retrieved {len(retrieved_chunks)} chunks for query")
            return "\n\n".join(retrieved_chunks)
        return ""

class IntentClassification(BaseModel):
    intent: str = Field(description="One of: greeting, product_inquiry, high_intent")
    confidence: float = Field(description="Confidence score between 0 and 1")
    reasoning: str = Field(description="Brief explanation")

class IntentClassifier:
    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm
        self.parser = JsonOutputParser(pydantic_object=IntentClassification)
        
        prompt = ChatPromptTemplate.from_template(
            """Classify the user's intent.

Message: {message}

Valid intents:
- greeting
- product_inquiry
- high_intent

Respond with JSON: intent, confidence (0-1), reasoning.

{format_instructions}"""
        )
        
        prompt = prompt.partial(format_instructions=self.parser.get_format_instructions())
        self.chain = prompt | self.llm | self.parser
    
    def classify(self, message: str) -> IntentClassification:
        try:
            result = self.chain.invoke({"message": message})
            if isinstance(result, dict):
                return IntentClassification(**result)
            return result
        except Exception as e:
            print(f"[IntentClassifier] Error parsing response: {e}")
            return IntentClassification(
                intent="product_inquiry",
                confidence=0.5,
                reasoning="Fallback"
            )

def classify_intent(state: AgentState, intent_classifier: IntentClassifier) -> dict:
    state["current_node"] = "classify_intent"
    
    if not state["messages"]:
        return {"intent": "greeting", "intent_confidence": 1.0}
    
    latest_message = state["messages"][-1]
    assert latest_message.content and isinstance(latest_message.content, str)
    
    classification = intent_classifier.classify(latest_message.content)
    
    print(f"[classify_intent] Message: '{latest_message.content[:40]}'")
    print(f"[classify_intent] Result: intent={classification.intent}, confidence={classification.confidence:.2f}")
    
    return {
        "intent": classification.intent,
        "intent_confidence": classification.confidence
    }

def retrieve_knowledge(state: AgentState, llm: ChatGoogleGenerativeAI) -> dict:
    state["current_node"] = "retrieve_knowledge"
    
    if not state["messages"]:
        return {"messages": [AIMessage(content="Hello! How can I help?")]}
    
    latest_user_msg = state["messages"][-1].content
    retrieved_context = state["rag_system"].retrieve(latest_user_msg, top_k=3)
    
    missing_fields = [f for f in ["name", "email", "platform"] if not state["collected_fields"].get(f)]
    lead_prompt = ""
    
    if state["intent"] == "high_intent" and missing_fields:
        if not state["collected_fields"].get("name"):
            lead_prompt = "Ask for name."
        elif not state["collected_fields"].get("email"):
            lead_prompt = "Ask for email."
        elif not state["collected_fields"].get("platform"):
            lead_prompt = "Ask for platform."
    
    system_prompt = f"""You are an AutoStream sales agent.

{retrieved_context}

Intent: {state['intent']}
{lead_prompt}"""
    
    messages = [SystemMessage(content=system_prompt), *state["messages"][-6:]]
    
    response = llm.invoke(messages)
    return {"messages": [response]}

def collect_lead_info(state: AgentState) -> dict:
    state["current_node"] = "collect_lead_info"
    
    extracted = extract_lead_fields_from_messages(state["messages"])
    
    for field in ["name", "email", "platform"]:
        if extracted[field] and not state["collected_fields"].get(field):
            state["collected_fields"][field] = extracted[field]
    
    if all_lead_fields_present(state["collected_fields"]):
        mock_lead_capture(
            state["collected_fields"]["name"],
            state["collected_fields"]["email"],
            state["collected_fields"]["platform"]
        )
        return {
            "messages": [AIMessage(content="Thanks! We'll reach out soon.")],
            "collected_fields": state["collected_fields"]
        }
    
    missing = [f for f in ["name", "email", "platform"] if not state["collected_fields"].get(f)]
    if missing:
        prompts = {
            "name": "Your name?",
            "email": "Your email?",
            "platform": "Your platform?"
        }
        return {
            "messages": [AIMessage(content=prompts[missing[0]])],
            "collected_fields": state["collected_fields"]
        }
    
    return {"collected_fields": state["collected_fields"]}

def create_agent_graph(llm: ChatGoogleGenerativeAI, intent_classifier: IntentClassifier):
    graph = StateGraph(AgentState)
    
    def node_classify_intent(state: AgentState):
        return classify_intent(state, intent_classifier)
    
    def node_retrieve_knowledge(state: AgentState):
        return retrieve_knowledge(state, llm)
    
    graph.add_node("classify_intent", node_classify_intent)
    graph.add_node("retrieve_knowledge", node_retrieve_knowledge)
    graph.add_node("collect_lead_info", collect_lead_info)
    
    def route_after_retrieve(state: AgentState):
        return "collect_lead_info" if state["intent"] == "high_intent" else END
    
    graph.add_edge("classify_intent", "retrieve_knowledge")
    graph.add_conditional_edges("retrieve_knowledge", route_after_retrieve)
    graph.add_edge("collect_lead_info", END)
    graph.set_entry_point("classify_intent")
    
    return graph.compile()

def main():
    print("Initializing AutoStream Agent...")
    kb_content = load_knowledge_base()
    
    rag_system = RAGSystem(kb_content)
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.7
    )
    
    intent_classifier = IntentClassifier(llm)
    graph = create_agent_graph(llm, intent_classifier)
    
    state = {
        "messages": [],
        "intent": "greeting",
        "intent_confidence": 0.0,
        "collected_fields": {"name": None, "email": None, "platform": None},
        "knowledge_base": kb_content,
        "current_node": "start",
        "rag_system": rag_system,
        "intent_classifier": intent_classifier
    }
    
    while True:
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break
        
        state["messages"].append(HumanMessage(content=user_input))
        
        try:
            state = graph.invoke(state)
            
            for msg in reversed(state["messages"]):
                if isinstance(msg, AIMessage) and not msg.content.startswith("["):
                    print(f"\nAgent: {msg.content}\n")
                    break
        
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()