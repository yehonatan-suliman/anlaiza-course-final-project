"""Buy / add-stock understanding test: real AI steps + validation, compared with what's expected.

Needs Ollama and the database, like the bot. Run from the project root after any prompt change:
    .venv/Scripts/python.exe tests/buy_eval.py
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from langchain_core.messages import AIMessage as A, HumanMessage as H  # noqa: E402
from database.vector_db import db  # noqa: E402
from nodes.buy_request_structure import structure_buy_request  # noqa: E402
from nodes.buy_request_validation import BuyRequest, OrderItem, validate_buy_request  # noqa: E402
from utils.mcp_tools import load_catalog  # noqa: E402

PREV = [H("2 milk 1% and a hummus"), A("Your order:\n- 2 x Milk 1%\n- 1 x Hummus"), H("continue"), A("Order placed!")]
WATER_Q = [H("buy water"), A("Which water do you want?")]
MILK_Q = [H("i want to buy milk"), A("Which milk do you want: Milk 1%, Milk 3% or Oat milk?")]

# (message, history, current order, expected {name: containers}, a question expected?)
CASES = [
    ("buy water", None, None, {"Mineral water 6-pack": 1}, False),
    ("add water", None, None, {"Mineral water 6-pack": 1}, False),
    ("a 6-pack of water", None, None, {"Mineral water 6-pack": 1}, False),
    ("2 6-packs of water", None, None, {"Mineral water 6-pack": 2}, False),
    ("6-pack", WATER_Q, None, {"Mineral water 6-pack": 1}, False),
    ("12 eggs", None, None, {"Eggs L (12)": 1}, False),
    ("24 eggs", None, None, {"Eggs L (12)": 2}, False),
    ("2 cartons of eggs", None, None, {"Eggs L (12)": 2}, False),
    ("6 eggs and a pizza", None, None, {}, True),
    ("i want milk", PREV, None, {}, True),
    ("1%", MILK_Q, None, {"Milk 1%": 1}, False),
    ("3%, 2 of them", MILK_Q, None, {"Milk 3%": 2}, False),
    ("the same as before", PREV, None, {"Milk 1%": 2, "Hummus": 1}, False),
    ("2 milk 3% and 1 kg bananas", None, None, {"Milk 3%": 2, "Bananas": 1}, False),
    ("half a kilo of yellow cheese", None, None, {"Yellow cheese": 0.5}, False),
    ("500 g yellow cheese", None, None, {"Yellow cheese": 0.5}, False),
    ("a coke", None, None, {"Cola 1.5L": 1}, False),
    ("3 rice 1kg", None, None, {"Rice 1kg": 3}, False),
    ("add 2 hummus", None, [("Mineral water 6-pack", 1)], {"Mineral water 6-pack": 1, "Hummus": 2}, False),
    ("remove the water", None, [("Mineral water 6-pack", 1), ("Hummus", 2)], {"Hummus": 2}, False),
]


async def main():
    catalog = await load_catalog()
    await asyncio.to_thread(db.sync_products, catalog)  # like main.py at startup
    ids = {p["name"]: p["id"] for p in catalog.values()}
    passed = 0
    for text, history, current, expected, question in CASES:
        cur = BuyRequest(items=[OrderItem(product_id=ids[n], product_name=n, quantity=q) for n, q in current]) if current else None
        start = time.time()
        ex = await structure_buy_request(text, catalog, current=cur, history=history)
        order = validate_buy_request(ex, catalog, check_stock=False)
        got = {i.product_name: i.quantity for i in order.items}
        ok = got == expected and (bool(order.unclear) == question)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {text!r:32} {time.time() - start:4.1f}s  got={got} unclear={order.unclear!r}"
              + ("" if ok else f"  expected={expected} question={question}"))
    print(f"\n{passed}/{len(CASES)} passed")


asyncio.run(main())
