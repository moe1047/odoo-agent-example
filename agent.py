import json
from typing import Any, Dict, List, Literal, Optional, Callable
from pydantic import BaseModel, Field
from datetime import datetime

# --- 1. Data Models (The Agent's "Mind" and "Language") ---
# These Pydantic models define the structure of the agent's state and actions.

class PlanStep(BaseModel):
    """A single step in the agent's plan."""
    step: str = Field(..., description="A description of this step.")
    tool: str = Field(..., description="The tool to be used for this step.")
    args: Dict[str, Any] = Field(default_factory=dict, description="The arguments for the tool.")
    status: Literal["pending", "completed", "failed"] = "pending"
    result: Optional[str] = None

class AgentAction(BaseModel):
    """The action the agent decides to take."""
    type: Literal["execute_tool", "update_plan", "finish"]
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    new_plan: Optional[List[PlanStep]] = None
    final_answer: Optional[str] = None

class AgentResponse(BaseModel):
    """The complete response from the agent's brain, including thought and action."""
    thought: str = Field(..., description="The agent's reasoning for its chosen action.")
    action: AgentAction

class CognitiveAgentState(BaseModel):
    """The agent's entire world view, passed to the LLM on each turn."""
    goal: str
    current_datetime: str
    working_plan: List[PlanStep] = Field(default_factory=list)
    history: List[Dict[str, Any]] = Field(default_factory=list)


# --- 2. System Prompt (The Agent's "Constitution") ---
# This prompt defines the agent's role, rules, and how it should reason.

SYSTEM_PROMPT = """
# Role: The Reflective OODA Agent
Your goal is to achieve the user's high-level objective by operating in a continuous Observe-Orient-Decide-Act (OODA) loop.

# Constitution
- **Principle 1**: You must always understand the context before acting.
- **Principle 2**: You must create a plan before executing complex tasks.
- **Principle 3**: You must reflect on the outcome of your actions and adapt your plan if it is not working.

# State (Your World View)
On each turn, you will be given your current `State` in JSON format. This includes your goal, the current time, your working plan, and the history of your past actions.

# Process (Your OODA Loop)
1.  **Observe**: Analyze your current `State`.
2.  **Orient (Thought)**: Based on your Constitution and the State, formulate a `thought` explaining your assessment and your strategy.
3.  **Decide & Act (Action)**: Based on your `thought`, choose **one single action** to output in the specified JSON format.

# Available Actions
1.  `update_plan`: Create or modify your plan. This is your primary reflection mechanism.
2.  `execute_tool`: Run the next pending step in your plan.
3.  `finish`: End the process and respond to the user with a final answer.
"""


# --- 3. Agent Brain (The "Orient & Decide" Function) ---
# This function formats the prompt and calls the LLM to get the agent's decision.

def get_agent_decision(state: CognitiveAgentState, planner_llm) -> AgentResponse:
    """
    Calls the LLM with the current state to get the next action.
    """
    formatted_prompt = f"{SYSTEM_PROMPT}\n\n# Current State:\n```json\n{state.model_dump_json(indent=2)}\n```"
    
    response_dict = planner_llm.invoke(formatted_prompt)
    
    return AgentResponse.model_validate(response_dict)


# --- 4. The Orchestrator (The "Act" and Loop Enforcement) ---
# This is the core Python function that runs the agent's OODA loop.

def run_cognitive_agent(
    initial_state: CognitiveAgentState,
    planner_llm,
    tool_registry: Dict[str, Callable],
    max_steps: int = 10,
):
    """
    Runs the OODA loop for the cognitive agent.
    """
    state = initial_state
    for i in range(max_steps):
        print(f"\n--- Step {i + 1}/{max_steps} ---")
        print(f"Goal: {state.goal}")
        print(f"Plan: {[s.step for s in state.working_plan]}")

        # 1. Observe, Orient, & Decide: Call the agent's brain
        agent_response = get_agent_decision(state, planner_llm)
        action = agent_response.action
        state.history.append(
            {"thought": agent_response.thought, "action": action.model_dump()}
        )
        print(f"Thought: {agent_response.thought}")
        print(f"Action: {action.type}")

        # 2. Act: Execute the decided action
        if action.type == "finish":
            print(f"--- Agent Finished ---")
            return {"final_answer": action.final_answer, "state": state}

        elif action.type == "update_plan":
            print(f"Updating plan.")
            state.working_plan = action.new_plan
            state.history.append({"observation": "Plan has been updated."})

        elif action.type == "execute_tool":
            tool_name = action.tool_name
            tool_args = action.tool_args
            print(f"Executing Tool: {tool_name} with args {tool_args}")

            if tool_name not in tool_registry:
                result = f"Error: Tool '{tool_name}' not found."
            else:
                try:
                    result = tool_registry[tool_name](**tool_args)
                except Exception as e:
                    result = f"Error executing tool: {e}"
            
            print(f"Tool Result: {result}")
            state.history.append({"observation": result})

            # The orchestrator automatically updates the plan state.
            for step in state.working_plan:
                if step.tool == tool_name and step.status == "pending":
                    step.status = "completed" if "Error" not in str(result) else "failed"
                    step.result = str(result)
                    break
    
    print("--- Max steps reached ---")
    return {"final_answer": "Max steps reached.", "state": state}


# --- 5. Example Usage (The Test Harness) ---

if __name__ == "__main__":
    # 5a. Define Mock Tools for the example
    def search_tasks(query: str) -> Dict:
        print(f"--- MOCK TOOL: Searching for tasks matching '{query}' ---")
        return {"status": "success", "data": []}

    def respond_to_user(message: str) -> Dict:
        print(f"--- MOCK TOOL: Responding to user with message: '{message}' ---")
        return {"status": "success"}

    tool_registry = {
        "search_tasks": search_tasks,
        "respond_to_user": respond_to_user,
    }

    # 5b. Define a Mock Planner to simulate LLM behavior
    class MockPlanner:
        """
        Simulates the LLM's decision-making process for this specific test case.
        """
        def __init__(self):
            self.call_count = 0

        def invoke(self, prompt: str) -> Dict:
            self.call_count += 1
            if self.call_count == 1:
                return {
                    "thought": "The user wants to find a task, but I have no plan. I will create a plan to first search for the task, and then respond based on the result.",
                    "action": {
                        "type": "update_plan",
                        "new_plan": [
                            {"step": "Find the 'urgent' task", "tool": "search_tasks", "args": {"query": "urgent"}},
                            {"step": "Report findings to user", "tool": "respond_to_user", "args": {"message": "This message will be replaced."}}
                        ]
                    }
                }
            elif self.call_count == 2:
                return {
                    "thought": "I have a plan. The first step is to search for the task. I will execute the 'search_tasks' tool.",
                    "action": {
                        "type": "execute_tool",
                        "tool_name": "search_tasks",
                        "tool_args": {"query": "urgent"}
                    }
                }
            elif self.call_count == 3:
                return {
                    "thought": "Observation: The search returned no results. My plan to 'Report findings' is now invalid. I must replan to inform the user that the task was not found.",
                    "action": {
                        "type": "update_plan",
                        "new_plan": [
                            {"step": "Find the 'urgent' task", "tool": "search_tasks", "args": {"query": "urgent"}, "status": "completed", "result": "{'status': 'success', 'data': []}"},
                            {"step": "Inform user task not found", "tool": "respond_to_user", "args": {"message": "I could not find any tasks matching 'urgent'."}}
                        ]
                    }
                }
            elif self.call_count == 4:
                 return {
                    "thought": "I have a new, corrected plan. I will now execute the step to inform the user.",
                    "action": {
                        "type": "execute_tool",
                        "tool_name": "respond_to_user",
                        "tool_args": {"message": "I could not find any tasks matching 'urgent'."}
                    }
                }
            else:
                return {
                    "thought": "All steps in my plan are complete. The goal is achieved.",
                    "action": {
                        "type": "finish",
                        "final_answer": "I have informed the user that the task was not found."
                    }
                }

    # 5c. Define the Initial State and Run the Agent
    initial_agent_state = CognitiveAgentState(
        goal="The user wants to find the 'urgent' task.",
        current_datetime=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        working_plan=[]
    )

    final_result = run_cognitive_agent(
        initial_state=initial_agent_state,
        planner_llm=MockPlanner(),
        tool_registry=tool_registry,
    )

    print("\n--- FINAL RESULT ---")
    print(json.dumps(final_result, indent=2, default=str))
