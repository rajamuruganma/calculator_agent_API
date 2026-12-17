
import ollama
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

# ---------------------------------
# 1. Initialize FastAPI
# ---------------------------------

app = FastAPI(
    title="Calculator Agent API",
    description="AI-powered Calculator using Ollama Tool Calling",
    version="1.0.0"
)

MODEL_NAME = "llama3.2:latest"

# ---------------------------------
# 2. Define Calculator Tools
# ---------------------------------

def addition(a: float, b: float):
    return a + b

def subtraction(a: float, b: float):
    return a - b

def multiplication(a: float, b: float):
    return a * b

def division(a: float, b: float):
    if b == 0:
        raise ValueError("Cannot divide by zero")

    return a / b

# ---------------------------------
# 3. Register Tools with Ollama
# ---------------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "addition",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "subtraction",
            "description": "Subtract the second number from the first",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "multiplication",
            "description": "Multiply two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "division",
            "description": "Divide the first number by the second",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    }
]

# ---------------------------------
# 4. Map Tool Names to Python Functions
# ---------------------------------

available_functions = {
    "addition": addition,
    "subtraction": subtraction,
    "multiplication": multiplication,
    "division": division
}

# ---------------------------------
# 5. Pydantic Request Model
# ---------------------------------

class CalculationRequest(BaseModel):
    num1: float = Field(description="First number")
    num2: float = Field(description="Second number")
    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ]

# ---------------------------------
# 6. Calculator Agent
# ---------------------------------

def calculator_agent(num1, num2, operation):

    operation_map = {
        "add": "addition",
        "subtract": "subtraction",
        "multiply": "multiplication",
        "divide": "division"
    }

    expected_tool = operation_map[operation]

    prompt = f"""
    You are a calculator AI agent.

    Your task is to perform the following operation:
    First number: {num1}
    Second number: {num2}
    Operation: {operation}

    You MUST call the appropriate calculator tool.
    Do not calculate the result yourself.
    Do not select a different operation.
    """

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            tools=tools
        )

        message = response.message

        if not message.tool_calls:
            raise RuntimeError(
                "AI agent did not call a calculator tool"
            )

        # Execute the tool selected by the AI agent
        for tool_call in message.tool_calls:

            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments

            if tool_name != expected_tool:
                raise RuntimeError(
                    "AI agent selected an incorrect tool"
                )

            if tool_name not in available_functions:
                raise RuntimeError("Unknown tool selected")

            # Use API-provided numbers, not model-generated arguments
            result = available_functions[tool_name](
                num1,
                num2
            )

            return {
                "tool_used": tool_name,
                "result": result
            }

        raise RuntimeError("No calculator tool was executed")

    except ValueError:
        raise

    except Exception as e:
        raise RuntimeError(str(e))

# ---------------------------------
# 7. Home Endpoint
# ---------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Calculator Agent API",
        "model": MODEL_NAME,
        "available_operations": [
            "add",
            "subtract",
            "multiply",
            "divide"
        ]
    }

# ---------------------------------
# 8. Calculate Endpoint
# ---------------------------------

@app.post("/calculate")
def calculate(request: CalculationRequest):

    try:

        response = calculator_agent(
            request.num1,
            request.num2,
            request.operation
        )

        return {
            "status": "success",
            "input": {
                "num1": request.num1,
                "num2": request.num2,
                "operation": request.operation
            },
            "agent": "Ollama AI Agent",
            "tool_used": response["tool_used"],
            "result": response["result"]
        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=502,
            detail=f"Calculator agent error: {str(e)}"
        )