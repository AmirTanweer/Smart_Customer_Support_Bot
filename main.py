import os 
from typing import TypedDict,Literal

from dotenv import load_dotenv

from langchain_core.messages import HumanMessage,SystemMessage,AIMessage

from langgraph.graph import START, END, StateGraph

from langchain_groq import ChatGroq



load_dotenv()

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

llm=ChatGroq(model="llama-3.3-70b-versatile",api_key=os.getenv("GROQ_API_KEY"))

class AgentState(TypedDict):
    query:str
    category:str
    response:str

def DecideCategoryAgent(state: AgentState):
    print("🤖 Decide Category Agent is running...")
    
    system_prompt = """You are an ultra-precise classification router for a customer support system. 
Your ONLY job is to categorize a user query into EXACTLY one of two categories: 'tech' or 'refund'.

RULES:
1. Output MUST be a single word: either 'tech' or 'refund'.
2. Do NOT output any punctuation, spaces, explanations, quotes, or additional text.
3. If the query mentions money, charges, subscriptions, billing, receipts, double charges, or returning a purchase -> Classify as 'refund'.
4. If the query mentions app crashes, bugs, errors, login issues, loading problems, frozen screens, slow performance, or software glitches -> Classify as 'tech'.
5. If ambiguous, prioritize the primary intent of the user.

EXAMPLES:
User Query: "My screen turned blue and closed the app."
Output: tech

User Query: "I was billed twice on my credit card last week."
Output: refund

User Query: "ERR_MEM_ALLOC_FAILED on my Mac."
Output: tech

User Query: "I want my money back for this product."
Output: refund
"""

    prompt = f"User Query: {state['query']}\nOutput:"
    
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt)
    ])
    
    cleaned_category = response.content.strip().lower()
    return {"category": cleaned_category}

def TechAgent(state:AgentState):
    print("Tech Agent is running")
    # Fetch demo context (simulating a database lookup)
    user_context = DEMO_TECH_DATABASE["user_101"]
    
    # Construct prompt with technical context
    system_prompt = f"""You are an expert technical support agent.
    Use the following user diagnostic data to help them resolve their issue:
    - Device: {user_context['user_info']['device']}
    - OS: {user_context['user_info']['os_version']}
    - Recent Error: {user_context['error_logs'][0]['error_code']}
    - Solutions: {user_context['recommended_troubleshooting']}
    """
    prompt=f"Provide the information : {state['query']}"

    response =llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt)

    ])
    return {'response':response.content}

def RefundAgent(state:AgentState):
    print("Refund Agent is running")
    return {'response':"Refund has successfully completed"}

def decide_next_step(state:AgentState) -> Literal["goto_tech","goto_refund"]:
    if(state["category"]=='tech'):
        print("🔀 Decision: Route to Tech")
        return "goto_tech"
    else:
        print("🔀 Decision: Route to Refund")
        return "goto_refund"




builder=StateGraph(AgentState)

builder.add_node('decide',DecideCategoryAgent)
builder.add_node('tech',TechAgent)
builder.add_node('refund',RefundAgent)

builder.add_edge(START,'decide')
builder.add_conditional_edges(
    'decide',
    decide_next_step,
    {
        'goto_refund':'refund',
        'goto_tech':'tech'
    }
)
builder.add_edge('tech', END)
builder.add_edge('refund', END)

app=builder.compile()


if __name__ == "__main__":
    user_input="What is my device name and app version"
    result = app.invoke({
        "query":user_input,
        "category":"",
        "response":""
        })
    print("--Final Response--\n")
    print("category -> ",result['category'])
    print("\n" + result["response"])
