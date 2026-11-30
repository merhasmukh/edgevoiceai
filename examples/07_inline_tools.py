"""
Example 07 — Inline Tool Registration with agent.tool()
=========================================================
Register tools directly on the agent instance using the
@agent.tool() decorator — useful for tools that need access
to application state or closures.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/07_inline_tools.py
"""

from edgevoiceai import VoiceAgent

# Application state shared with tools
shopping_cart: list[str] = []
ORDER_HISTORY: list[dict] = []

agent = VoiceAgent(
    system_instruction=(
        "You are a shopping assistant. Help the user manage their cart and place orders."
    ),
    memory=True,
)


@agent.tool()
def add_to_cart(item: str, quantity: int = 1) -> str:
    """Adds an item to the shopping cart.

    Args:
        item: Name of the product to add.
        quantity: How many units to add (default 1).
    """
    for _ in range(quantity):
        shopping_cart.append(item)
    return f"Added {quantity}x {item} to cart. Cart now has {len(shopping_cart)} items."


@agent.tool()
def view_cart() -> str:
    """Shows all items currently in the shopping cart."""
    if not shopping_cart:
        return "Your cart is empty."
    from collections import Counter
    counts = Counter(shopping_cart)
    lines = [f"- {item}: {qty}" for item, qty in counts.items()]
    return "Your cart:\n" + "\n".join(lines)


@agent.tool()
def clear_cart() -> str:
    """Removes all items from the shopping cart."""
    shopping_cart.clear()
    return "Cart cleared."


@agent.tool()
async def place_order() -> str:
    """Places an order for all items currently in the cart."""
    if not shopping_cart:
        return "Your cart is empty. Please add items before placing an order."
    import uuid
    order_id = str(uuid.uuid4())[:8].upper()
    ORDER_HISTORY.append({"id": order_id, "items": list(shopping_cart)})
    shopping_cart.clear()
    return f"Order #{order_id} placed successfully! You'll receive a confirmation shortly."


agent.run()
