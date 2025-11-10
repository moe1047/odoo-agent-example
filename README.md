# OODA Agent: A Reflective AI Architecture

This repository contains a simple, self-contained implementation of a powerful, next-generation AI agent architecture based on the **OODA loop (Observe, Orient, Decide, Act)**. 

This approach builds a **reflective agent** that can create, execute, and dynamically adapt its own plans, making it more robust and resilient than simpler agent patterns like ReAct.

## The Core Concepts

The OODA Agent architecture is built on a few key principles:

1.  **Explicit, Structured State**: The agent's entire world view is captured in a `CognitiveAgentState` Pydantic model. This includes its `goal`, a `working_plan`, and a `history` of past actions.

2.  **Explicit Planning**: The agent doesn't just react; it plans. The `working_plan` is a first-class citizen of the state. The agent has a specific `update_plan` action to create or change its strategy.

3.  **The OODA Loop**: The agent operates in a cycle:
    -   **Observe**: It analyzes its full `CognitiveAgentState`.
    -   **Orient**: It forms a `thought` about its situation and whether its plan is still valid.
    -   **Decide**: It chooses a high-level action: `execute_tool`, `update_plan`, or `finish`.
    -   **Act**: A Python-based **Orchestrator** executes the action and reliably updates the state.

4.  **Model-Agnostic Actions**: The agent does not rely on a specific model's tool-calling API. Instead, it is prompted to return a JSON object that conforms to our `AgentAction` schema, making the architecture portable across different LLMs.

## Why is this better?

-   **Resilience**: It can gracefully handle failures. If a tool fails, the agent can observe the failure, orient itself, and decide to replan.
-   **Clarity of Intent**: The agent's actions (`update_plan`, `execute_tool`) are explicit and strategic, making its behavior easier to debug and understand.
-   **Robustness**: The orchestrator automatically updates the plan's status after execution, preventing the plan from becoming out-of-sync with reality—a common failure mode in other architectures.

## Getting Started

### 1. Setup

First, set up a virtual environment and install the required packages.

```bash
pip install -r requirements.txt
```

### 2. Run the Example

Execute the `agent.py` script. This script runs a self-contained example using a `MockPlanner` to simulate an LLM's behavior.

```bash
python agent.py
```

### 3. Understanding the Output

The example is designed to showcase the agent's ability to replan. You will see the following sequence in the output:

1.  **Step 1: Plan Creation**: The agent first creates a two-step plan to search for a task and then report the findings.
2.  **Step 2: Execution**: It executes the first step (`search_tasks`). The mock tool is hardcoded to return an empty list, simulating a failure to find the task.
3.  **Step 3: Reflection & Replanning**: The agent observes the empty result. It recognizes that its original plan is now invalid. It uses the `update_plan` action to create a *new*, corrected plan to inform the user that the task was not found.
4.  **Step 4: Execute New Plan**: The agent executes the new, correct step.
5.  **Step 5: Finish**: With all steps completed, the agent finishes the task.

This demonstrates a level of strategic adaptation that simple ReAct agents cannot achieve.
