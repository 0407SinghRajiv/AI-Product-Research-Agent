
import os
import json
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient


load_dotenv()

groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# Tool 1: Product Search
def product_search(query: str) -> str:
    try:
        response = tavily.search(
            query=query,
            max_results=4,
            search_depth="basic"
        )

        results = []

        for result in response["results"]:
            results.append(
                f"Title: {result['title']}\n"
                f"URL: {result['url']}\n"
                f"Content: {result['content']}"
            )

        return "\n\n".join(results)

    except Exception as e:
        return f"Search Failed: {e}"


# Tool 2: Calculate Discount
def calculate_discount(price: float, discount_percentage: float) -> str:
    try:
        if price < 0:
            return "Price cannot be negative"

        if discount_percentage < 0 or discount_percentage > 100:
            return "Discount must be between 0 and 100"

        discount_amount = price * (discount_percentage / 100)
        final_price = price - discount_amount

        return (
            f"Original Price: Rs.{price}\n"
            f"Discount Amount: Rs.{discount_amount}\n"
            f"Final Amount: Rs.{final_price}"
        )

    except Exception as e:
        return f"Calculation Failed: {e}"


# Tool 3: Check Budget
def check_budget(price: float, budget: float) -> str:
    try:
        if price < 0 or budget < 0:
            return "Price and budget cannot be negative"

        elif price <= budget:
            return "Product is Affordable"

        else:
            extra_amt = price - budget
            return f"Over budget you need to pay Rs.{extra_amt} extra"

    except Exception as e:
        return f"Calculation Failed: {e}"


# Available Tools
AVAILABLE_TOOLS = {
    "product_search": product_search,
    "calculate_discount": calculate_discount,
    "check_budget": check_budget,
}


# Tools Definition for the LLM
tools = [
    {
        "type": "function",
        "function": {
            "name": "product_search",
            "description": (
                "Search the web for current product information, "
                "prices, specifications, reviews, and other relevant facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A specific and concise product search query."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_discount",
            "description": (
                "Calculate the discount amount and final price "
                "using the original price and discount percentage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "Original price of the product."
                    },
                    "discount_percentage": {
                        "type": "number",
                        "description": "Discount percentage, between 0 and 100."
                    }
                },
                "required": ["price", "discount_percentage"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_budget",
            "description": (
                "Check whether a product price is within the user's budget. "
                "If it exceeds the budget, calculate how much extra money is needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "Price of the product."
                    },
                    "budget": {
                        "type": "number",
                        "description": "Maximum amount the user can spend."
                    }
                },
                "required": ["price", "budget"]
            }
        }
    }
]


# Agent Instructions
SYSTEM_PROMPT = """
You are an AI Product Research Assistant.

Your job is to help users research products,
calculate discounts, and make budget decisions.

Rules:

1. Use product_search for current product information, prices, specifications, and reviews.

2. Use calculate_discount for discount calculations.

3. Use check_budget to check whether a product is within the user's budget.

4. You may call multiple tools when necessary.

5. Use the correct tool based on the user's request.

6. Never invent product prices, specifications, calculations, or source URLs.

7. If required information is missing, ask the user for clarification.

8. Include useful source URLs from web search results.

9. Clearly explain the results in simple language.

10. When you have enough information, provide a helpful final answer without calling more tools.
"""


# Agent Loop
def run_agent(question: str, max_iteration: int = 10):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for iteration in range(max_iteration):

        response = groq.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print("FINAL ANSWER:")
            print(message.content)
            return message.content

        for tool_call in message.tool_calls:

            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            if tool_name not in AVAILABLE_TOOLS:
                result = f"Unknown tool: {tool_name}"

            else:
                result = AVAILABLE_TOOLS[tool_name](**arguments)

            print("Tool result received.")

            # Send result back to the LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    print("\nMaximum iterations reached.")

    return (
        "I couldn't complete the task "
        "within the iteration limit."
    )

if __name__ == "__main__":
    question = input("\nAsk me anything: ")
    run_agent(question)
