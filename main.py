import os
from typing import TypedDict, Literal
from dotenv import load_dotenv

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, END, StateGraph
from langchain_groq import ChatGroq

# ------------------------------------------------------------------------------
# 1. Page Configuration & Environment Setup
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Customer Support Bot",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Mock Diagnostic Database
DEMO_TECH_DATABASE = {
    "user_101": {
        "user_info": {
            "name": "Sarah Jenkins",
            "account_tier": "Premium",
            "device": "MacBook Pro (M2, 2023)",
            "os_version": "macOS Sonoma 14.5",
            "app_version": "v3.12.0"
        },
        "recent_ticket_topic": "App Crashing on Launch",
        "error_logs": [
            {
                "timestamp": "2026-08-08 10:15:22",
                "error_code": "ERR_MEM_ALLOC_FAILED",
                "message": "Out of memory error when loading cache."
            }
        ],
        "system_status": {
            "license_active": True,
            "cloud_sync_enabled": True,
            "storage_used_gb": 14.2
        },
        "recommended_troubleshooting": [
            "1. Clear application cache from Settings > Storage.",
            "2. Ensure at least 5GB free disk space.",
            "3. Restart the app in Safe Mode."
        ]
    }
}

# ------------------------------------------------------------------------------
# 2. Sidebar: Display Demo Database Info
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("👤 Mock User Profile")
    user_data = DEMO_TECH_DATABASE["user_101"]
    
    st.markdown(f"**Name:** {user_data['user_info']['name']}")
    st.markdown(f"**Tier:** `{user_data['user_info']['account_tier']}`")
    st.markdown(f"**Device:** {user_data['user_info']['device']}")
    st.markdown(f"**OS:** {user_data['user_info']['os_version']}")
    st.markdown(f"**App Version:** `{user_data['user_info']['app_version']}`")
    
    st.divider()
    st.subheader("⚠️ Diagnostic Logs")
    st.error(f"**Error Code:** {user_data['error_logs'][0]['error_code']}")
    st.caption(f"**Details:** {user_data['error_logs'][0]['message']}")

# ------------------------------------------------------------------------------
# 3. LangGraph Workflow Definition
# ------------------------------------------------------------------------------
class AgentState(TypedDict):
    query: str
    category: str
    response: str

def build_support_graph(llm):
    
    def DecideCategoryAgent(state: AgentState):
        system_prompt = """You are an ultra-precise classification router for a customer support system. 
Your ONLY job is to categorize a user query into EXACTLY one of two categories: 'tech' or 'refund'.

RULES:
1. Output MUST be a single word: either 'tech' or 'refund'.
2. Do NOT output any punctuation, spaces, explanations, quotes, or additional text.
3. If the query mentions money, charges, subscriptions, billing, receipts, double charges, returning a purchase, or asking about app versions/device details -> Classify accordingly.
4. If the query mentions app crashes, bugs, errors, login issues, loading problems, device hardware, software versions, frozen screens, slow performance, or software glitches -> Classify as 'tech'.
5. If ambiguous, prioritize the primary intent of the user.

EXAMPLES:
User Query: "What is my device name and app version"
Output: tech

User Query: "My screen turned blue and closed the app."
Output: tech

User Query: "I was billed twice on my credit card last week."
Output: refund
"""
        prompt = f"User Query: {state['query']}\nOutput:"
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt)
        ])
        return {"category": response.content.strip().lower()}

    def TechAgent(state: AgentState):
        user_context = DEMO_TECH_DATABASE["user_101"]
        system_prompt = f"""You are an expert technical support agent.
Use the following user diagnostic data to help them resolve their issue:
- Name: {user_context['user_info']['name']}
- Device: {user_context['user_info']['device']}
- OS: {user_context['user_info']['os_version']}
- App Version: {user_context['user_info']['app_version']}
- Recent Error: {user_context['error_logs'][0]['error_code']}
- Solutions: {user_context['recommended_troubleshooting']}
"""
        prompt = f"Provide the information : {state['query']}"
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt)
        ])
        return {'response': response.content}

    def RefundAgent(state: AgentState):
        prompt = f"Respond politely to this refund query: {state['query']}"
        response = llm.invoke([
            SystemMessage(content="You are a helpful billing & refund support agent."),
            HumanMessage(content=prompt)
        ])
        return {'response': response.content}

    def decide_next_step(state: AgentState) -> Literal["goto_tech", "goto_refund"]:
        if "tech" in state["category"]:
            return "goto_tech"
        else:
            return "goto_refund"

    builder = StateGraph(AgentState)
    builder.add_node('decide', DecideCategoryAgent)
    builder.add_node('tech', TechAgent)
    builder.add_node('refund', RefundAgent)

    builder.add_edge(START, 'decide')
    builder.add_conditional_edges(
        'decide',
        decide_next_step,
        {
            'goto_refund': 'refund',
            'goto_tech': 'tech'
        }
    )
    builder.add_edge('tech', END)
    builder.add_edge('refund', END)

    return builder.compile()

# ------------------------------------------------------------------------------
# 4. Streamlit UI Layout & Logic
# ------------------------------------------------------------------------------
st.title("🤖 Smart Customer Support Router")
st.write("Powered by **LangGraph**, **Groq (Llama-3.3)**, and **Streamlit**.")

# Check API key before running
if not groq_api_key:
    st.error("⚠️ `GROQ_API_KEY` not found in `.env` file or environment variables.")
    st.stop()

# Initialize Chat Memory in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "category" in msg:
            st.caption(f"🏷️ Routed Category: `{msg['category']}`")

# Handle User Input
if user_input := st.chat_input("How can I help you today? (e.g., 'What is my device name?' or 'I want a refund')"):
    
    # Display user query in chat
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Process via LangGraph with a status widget
    with st.chat_message("assistant"):
        with st.status("🤖 Processing request...", expanded=True) as status:
            st.write("🔍 **Router Agent:** Categorizing query intent...")
            
            # Initialize LLM & Compiled Graph
            llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
            app = build_support_graph(llm)
            
            # Execute Graph
            result = app.invoke({
                "query": user_input,
                "category": "",
                "response": ""
            })
            
            category = result.get("category", "unknown")
            if "tech" in category:
                st.write("🔧 **Tech Agent:** Fetching system diagnostics and formulating resolution...")
            else:
                st.write("💳 **Refund Agent:** Checking billing status and processing request...")

            status.update(label=f"Completed! Routed to `{category.upper()}` Agent", state="complete", expanded=False)

        # Output Final Response
        response_text = result["response"]
        st.markdown(response_text)
        st.caption(f"🏷️ Routed Category: `{category}`")
        
        # Save response in session state history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "category": category
        })