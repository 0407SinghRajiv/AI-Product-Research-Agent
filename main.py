
import os
import json
import re
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient


load_dotenv()

groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


CURRENCY_ALIASES = {
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
}

PRICE_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])(?P<prefix>₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£)\s*"
    r"(?P<amount_pre>\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?))"
    r"|(?:(?P<amount_post>\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"\s*(?P<suffix>INR|USD|EUR|GBP|Rs\.?|rupees?|dollars?)(?![A-Za-z]))",
    re.IGNORECASE,
)

EXCLUDED_BEFORE_PATTERN = re.compile(
    r"(?:under|below|within|up\s*to|upto|less\s+than|budget\s+(?:of|is)|"
    r"save|saving|discount\s+(?:of|is)|cashback|emi(?:\s+of|\s+starting\s+at|\s+from)?)\s*$",
    re.IGNORECASE,
)

EXCLUDED_AFTER_PATTERN = re.compile(
    r"^\s*(?:off\b|discount\b|cashback\b|/\s*(?:mo|month)\b|per\s+month\b|p\.?m\.?\b|emi\b)",
    re.IGNORECASE,
)


def normalize_currency(currency: str | None) -> str | None:
    if not currency or not isinstance(currency, str):
        return None
    cleaned = currency.strip().lower()
    return CURRENCY_ALIASES.get(cleaned)


def _extract_unique_price(text: str) -> tuple[float | None, str | None]:
    if not text:
        return None, None

    matches: set[tuple[float, str]] = set()
    for match in PRICE_PATTERN.finditer(text):
        before = text[max(0, match.start() - 32):match.start()]
        after = text[match.end():match.end() + 20]

        if EXCLUDED_BEFORE_PATTERN.search(before) or EXCLUDED_AFTER_PATTERN.search(after):
            continue

        raw_currency = match.group("prefix") or match.group("suffix")
        raw_amount = match.group("amount_pre") or match.group("amount_post")

        currency = normalize_currency(raw_currency)
        if not currency or not raw_amount:
            continue

        try:
            amount = float(raw_amount.replace(",", ""))
        except ValueError:
            continue

        if amount <= 0:
            continue

        matches.add((amount, currency))

    if len(matches) == 1:
        return next(iter(matches))

    return None, None


def extract_price_and_currency(title: str, content: str) -> tuple[float | None, str | None]:
    price, currency = _extract_unique_price(title)
    if price is not None:
        return price, currency

    return _extract_unique_price(content)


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
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "")
            price, currency = extract_price_and_currency(title, content)

            results.append({
                "title": title,
                "url": url,
                "price": price,
                "currency": currency,
                "content": content,
            })

        return json.dumps({"results": results}, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"error": f"Search Failed: {e}"})


# Tool 2: Calculate Discount
def calculate_discount(
    price: float,
    discount_percentage: float,
    currency: str = "INR"
) -> str:
    try:
        norm_currency = normalize_currency(currency)
        if not norm_currency:
            return json.dumps({
                "error": f"Unsupported or missing currency: {currency}. Use INR, USD, EUR, or GBP."
            })

        if price < 0:
            return json.dumps({"error": "Price cannot be negative"})

        if discount_percentage < 0 or discount_percentage > 100:
            return json.dumps({"error": "Discount must be between 0 and 100"})

        discount_amount = round(price * (discount_percentage / 100), 2)
        final_price = round(price - discount_amount, 2)

        return json.dumps({
            "currency": norm_currency,
            "original_price": round(float(price), 2),
            "discount_percentage": float(discount_percentage),
            "discount_amount": discount_amount,
            "final_price": final_price,
        })

    except Exception as e:
        return json.dumps({"error": f"Calculation Failed: {e}"})


# Tool 3: Check Budget
def check_budget(
    price: float,
    budget: float,
    price_currency: str = "INR",
    budget_currency: str = "INR"
) -> str:
    try:
        norm_price_currency = normalize_currency(price_currency)
        norm_budget_currency = normalize_currency(budget_currency)

        if not norm_price_currency or not norm_budget_currency:
            return json.dumps({
                "error": "Unsupported or missing currency. Use INR, USD, EUR, or GBP."
            })

        if price < 0 or budget < 0:
            return json.dumps({"error": "Price and budget cannot be negative"})

        if norm_price_currency != norm_budget_currency:
            return json.dumps({
                "error": (
                    f"Currency mismatch: product price is in {norm_price_currency}, "
                    f"but budget is in {norm_budget_currency}. "
                    "Cannot compare different currencies without conversion."
                )
            })

        if price <= budget:
            return json.dumps({
                "affordable": True,
                "currency": norm_budget_currency,
                "price": round(float(price), 2),
                "budget": round(float(budget), 2),
                "remaining_budget": round(float(budget - price), 2),
            })

        extra_amt = round(float(price - budget), 2)
        return json.dumps({
            "affordable": False,
            "currency": norm_budget_currency,
            "price": round(float(price), 2),
            "budget": round(float(budget), 2),
            "extra_amount_required": extra_amt,
        })

    except Exception as e:
        return json.dumps({"error": f"Calculation Failed: {e}"})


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
                "Search the web for current product information, prices, "
                "specifications, and reviews. Returns structured JSON with "
                "title, url, price, currency (null when no single exact price "
                "is found), and content for each result."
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
                "using the original price, discount percentage, and currency."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "Original numeric price of the product."
                    },
                    "discount_percentage": {
                        "type": "number",
                        "description": "Discount percentage, between 0 and 100."
                    },
                    "currency": {
                        "type": "string",
                        "description": "ISO currency code for the price (e.g., INR, USD, EUR, GBP)."
                    }
                },
                "required": ["price", "discount_percentage", "currency"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_budget",
            "description": (
                "Check whether a product price is within the user's budget. "
                "Requires currencies for both values so different currencies "
                "are never compared directly. Returns remaining budget or extra amount needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "Numeric price of the product."
                    },
                    "budget": {
                        "type": "number",
                        "description": "Maximum numeric amount the user can spend."
                    },
                    "price_currency": {
                        "type": "string",
                        "description": "ISO currency code for the product price (e.g., INR, USD, EUR, GBP)."
                    },
                    "budget_currency": {
                        "type": "string",
                        "description": "ISO currency code for the user's budget (e.g., INR, USD, EUR, GBP)."
                    }
                },
                "required": ["price", "budget", "price_currency", "budget_currency"]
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

6. Never invent product prices, currencies, specifications, calculations, or source URLs.

7. When product_search returns structured price and currency fields, pass those exact values to calculate_discount and check_budget.

8. If product_search returns null for price or currency, do not guess a number from ambiguous text—tell the user no exact price was extracted or ask for clarification.

9. Always pass currencies to calculate_discount and check_budget, and never compare different currencies without conversion.

10. If required information is missing, ask the user for clarification.

11. Include useful source URLs from web search results.

12. Clearly explain the results in simple language.

13. When you have enough information, provide a helpful final answer without calling more tools.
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
