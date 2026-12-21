from typing import TypedDict
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


# ==========================================
# 1. Initialize Ollama
# ==========================================

llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0
)


# ==========================================
# 2. Define State
# ==========================================

class ExpenseState(TypedDict):
    employee: str
    description: str
    amount: int
    ai_analysis: str
    decision: str
    status: str


# ==========================================
# 3. AI Analysis Node
# ==========================================

def analyze_expense(state: ExpenseState):

    prompt = f"""
    You are an expense analysis assistant.

    Employee: {state['employee']}
    Description: {state['description']}
    Amount: {state['amount']}

    Analyze this expense request.
    Give a short recommendation.
    Do not approve or reject the expense.
    """

    response = llm.invoke(prompt)

    print("\nAI ANALYSIS:")
    print(response.content)

    return {
        "ai_analysis": response.content
    }


# ==========================================
# 4. Human Approval Node
# ==========================================

def human_approval(state: ExpenseState):

    decision = interrupt({
        "message": "Human approval required",
        "employee": state["employee"],
        "description": state["description"],
        "amount": state["amount"],
        "ai_analysis": state["ai_analysis"],
        "options": ["approved", "rejected"]
    })

    return {
        "decision": decision.lower().strip()
    }


# ==========================================
# 5. Approval Node
# ==========================================

def approve_expense(state: ExpenseState):

    print("\nExpense approved!")

    return {
        "status": "Expense approved successfully"
    }


# ==========================================
# 6. Rejection Node
# ==========================================

def reject_expense(state: ExpenseState):

    print("\nExpense rejected!")

    return {
        "status": "Expense rejected"
    }


# ==========================================
# 7. Conditional Routing
# ==========================================

def check_decision(state: ExpenseState):

    if state["decision"] == "approved":
        return "approve"

    return "reject"


# ==========================================
# 8. Create Graph
# ==========================================

graph = StateGraph(ExpenseState)

graph.add_node("analyze", analyze_expense)
graph.add_node("human_approval", human_approval)
graph.add_node("approve", approve_expense)
graph.add_node("reject", reject_expense)


# ==========================================
# 9. Connect Nodes
# ==========================================

graph.add_edge(START, "analyze")

graph.add_edge("analyze", "human_approval")

graph.add_conditional_edges(
    "human_approval",
    check_decision,
    {
        "approve": "approve",
        "reject": "reject"
    }
)

graph.add_edge("approve", END)
graph.add_edge("reject", END)


# ==========================================
# 10. Add Checkpointer
# ==========================================

memory = InMemorySaver()

app = graph.compile(
    checkpointer=memory
)


# ==========================================
# 11. Execute Graph
# ==========================================

config = {
    "configurable": {
        "thread_id": "expense-101"
    }
}

result = app.invoke(
    {
        "employee": "John",
        "description": "Business travel expenses",
        "amount": 5000,
        "ai_analysis": "",
        "decision": "",
        "status": ""
    },
    config=config
)


# ==========================================
# 12. Human Interaction
# ==========================================

if "__interrupt__" in result:

    print("\nHUMAN APPROVAL REQUIRED")

    approval = input(
        "Enter approved or rejected: "
    )

    result = app.invoke(
        Command(resume=approval),
        config=config
    )


# ==========================================
# 13. Final Result
# ==========================================

print("\nFINAL RESULT")
print(result["status"])
