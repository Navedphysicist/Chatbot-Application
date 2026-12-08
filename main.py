# main.py

from fastapi import FastAPI, HTTPException
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

# Initialize FastAPI app
app = FastAPI(
    title="Simple AI Chatbot API",
    description="An AI Chatbot API using LangGraph & FastAPI",
    version="1.0.0"
)

# Root health endpoint
@app.get("/")
def root():
    return {"message": "Simple AI Chatbot is running..."}

# Load environment variables
load_dotenv()

# Step 1: Initialize LangGraph Chatbot
def initialize_chat():
    """
    Initializes the LangGraph-based chatbot with memory and workflow.
    """
    try:
        # 1️⃣ Load OpenAI model via LangChain
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)

        # 2️⃣ Define chatbot state schema
        class ChatBotState(TypedDict):
            messages: Annotated[list, add_messages]

        # 3️⃣ Define chatbot node logic
        def chat(state: ChatBotState) -> ChatBotState:
            messages = state["messages"]
            response = llm.invoke(messages)
            return {"messages": [response]}

        # 4️⃣ Create graph (workflow)
        graph = StateGraph(ChatBotState)
        graph.add_node("chat", chat)
        graph.add_edge(START, "chat")
        graph.add_edge("chat", END)

        # 5️⃣ Add SQLite memory
        conn = sqlite3.connect("memory.db", check_same_thread=False)
        memory = SqliteSaver(conn)

        # 6️⃣ Compile chatbot
        workflow = graph.compile(checkpointer=memory)
        # workflow = graph.compile()
        return workflow

    except Exception as e:
        print(f"Error initializing the chatbot: {e}")
        return None

# Initialize chatbot
chatbot = initialize_chat()

# Static config for memory thread
config = {
    "configurable": {
        "thread_id": "1"
    }
}

# Request body model using Pydantic
class ChatRequest(BaseModel):
    question: str

# Step 2: Define Chat Endpoint
@app.post("/chat", tags=["Chatbot"])
def chat_endpoint(payload: ChatRequest):
    try:
        # Validate input
        if not payload.question.strip():
            return {"Error": "Question is required to get the response!"}

        if chatbot is None:
            return {"Error": "AI Service is not available!"}

        # Pass user question to chatbot
        result = chatbot.invoke({"messages": payload.question},config=config)

        return {"response": result["messages"][-1].content}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Something went wrong: {e}")
    
    