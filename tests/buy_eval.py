"""Buy, add-stock and add-product understanding test: real AI steps + validation, compared with what's expected.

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
from nodes.buy_request_structure import structure_buy_request, structure_stock_request  # noqa: E402
from nodes.buy_request_validation import BuyRequest, OrderItem, validate_buy_request  # noqa: E402
from nodes.add_product import product_card, structure_new_product, validate_new_product  # noqa: E402
from utils.mcp_tools import load_catalog  # noqa: E402

PREV = [H("2 milk 1% and a hummus"), A("Your order:\n- 2 x Milk 1%\n- 1 x Hummus"), H("continue"), A("Order placed!")]
WATER_Q = [H("buy water"), A("Which water do you want?")]
MILK_Q = [H("i want to buy milk"), A("Which milk do you want: Milk 1%, Milk 3% or Oat milk?")]

# (message, history, current order, expected {name: containers}, a question expected?)
CASES = [
    # 'water' -> Mineral water 6-pack (the match prompt's example), also now that Salt water exists;
    # 'a coke' asks: the store has Cola 1.5L and Cola Zero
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
    ("a coke", None, None, {}, True),
    ("3 rice 1kg", None, None, {"Rice 1kg": 3}, False),
    ("add 2 hummus", None, [("Mineral water 6-pack", 1)], {"Mineral water 6-pack": 1, "Hummus": 2}, False),
    ("remove the water", None, [("Mineral water 6-pack", 1), ("Hummus", 2)], {"Hummus": 2}, False),
]


LEFT = [H("how much ketchop left?"), A("Ketchop is currently out of stock.")]
# Add stock (staff): (message, history, expected {name: amount}, a question expected?)
# The Ketchop cases need the product 'Ketchop' in the store (added with add_product), else they're skipped.
STOCK_CASES = [
    ("add 20", LEFT, {"Ketchop": 20}, False),
    ("add 20 katchop", LEFT, {"Ketchop": 20}, False),
    ("add 20 bottles of ketchup", None, {"Ketchop": 20}, False),
    ("add 20 buttle to the Ketchop", None, {"Ketchop": 20}, False),
    ("add 20", None, {}, False),
    ("add 10 kg beaf", None, {"Ground beef": 10}, False),
    ("we received 10 kg beaf and 5 chiken", None, {"Ground beef": 10, "Chicken breast": 5}, False),
    ("add more meat", None, {}, True),
    ("add 5 breads", None, {}, True),
    ("add 5 pizzas", None, {}, True),
    ("20 cartons of milk 3% and 30 kg bananna", None, {"Milk 3%": 20, "Bananas": 30}, False),
]

# Add product works like a cart: the first message makes the product card, every next message is a
# change to that card (like the graph's change_product). Nothing is saved to the database.
# Every turn = (admin message, expected):
#   "card":  fields the card must have          "guessed": fields marked '(my guess)'
#   "ready": True = no problems (Confirm shown) / False = problems to fix
#   "ask":   words the problems must contain    "note": a word the note must contain
#   "or_ask": also OK when the problems contain these words (e.g. a product added since)
PRODUCT_CASES = [
    [("add a new product: almond milk, 14.90 per 1 liter carton, we have 20",
      {"ready": True, "card": {"price": 14.9, "container": "carton", "container_amount": 1, "unit": "liter",
                               "starting_stock": 20}, "guessed": ["category"]}),
     ("category drinks", {"ready": True, "card": {"category": "Drinks", "price": 14.9, "starting_stock": 20}})],
    [("we now sell mango, 12.90 per kilo", {"ready": False, "ask": ["stock"], "card": {"price": 12.9, "container": "by_weight"}}),
     ("we have 30", {"ready": True, "card": {"price": 12.9, "container": "by_weight", "starting_stock": 30}})],
    # nothing but the name: category + packaging guessed, price + stock asked
    [("add a new product: cookies", {"ready": False, "ask": ["price", "stock"], "card": {"name": "Cookies"},
                                     "guessed": ["category", "packaging"]}),
     ("9.90, a 200 g pack, none in stock", {"ready": True, "card": {"price": 9.9, "container": "pack",
                                            "container_amount": 200, "unit": "g", "starting_stock": 0}})],
    [("add a product: free range eggs, 24.90 for a carton of 12, we have 10",
      {"ready": True, "card": {"price": 24.9, "container": "carton", "container_amount": 12, "unit": "unit"}})],
    [("add new product cola 1.5 L, 8.90 a bottle", {"ready": False, "ask": ["already in the store"]})],
    [("add new product rice 1kg, 9.90 a bag of 1 kg", {"ready": False, "ask": ["already in the store"]})],
    [("add new product: whole milk 3%, 7.90 per 1 liter carton, 15 in stock",
      {"ready": True, "card": {"price": 7.9, "starting_stock": 15}, "note": "similar"})],
    [("add pepsi to the store", {"ready": False, "ask": ["price", "stock"], "guessed": ["packaging"]}),
     ("4$", {"ready": False, "ask": ["NIS"]}),
     ("4.90, we have 24", {"ready": True, "card": {"price": 4.9, "starting_stock": 24}}),
     ("bottle 18 pieces", {"ready": False, "ask": ["pack of 18"]}),
     ("make it a bottle of 1.5 liter", {"ready": True, "card": {"price": 4.9, "container": "bottle",
                                        "container_amount": 1.5, "unit": "liter", "starting_stock": 24}})],
    [("i what to add chomos", {"ready": False, "ask": ["price"], "card": {"name": "Chomos"}}),
     ("package", {"ready": False, "ask": ["price"], "card": {"name": "Chomos"}}),
     ("3$", {"ready": False, "ask": ["NIS"]}),
     # the name must stay Chomos (not 'Package'); if Chomos was added since, it's a duplicate
     ("14, a 500g package, none in stock", {"ready": True, "card": {"name": "Chomos", "price": 14,
                                            "container_amount": 500, "unit": "g", "starting_stock": 0},
                                            "or_ask": ["Chomos is already in the store"]})],
]


def _check_product(card, problems, note, expected) -> bool:
    text = " ".join(problems).lower()
    if card is not None and problems and "or_ask" in expected and all(w.lower() in text for w in expected["or_ask"]):
        return True
    if card is None:
        return False
    return (
        (not problems) == expected.get("ready", not problems)
        and all(w.lower() in text for w in expected.get("ask", []))
        and all(card.get(k) == v for k, v in expected.get("card", {}).items())
        and set(expected.get("guessed", [])) <= set(card.get("guessed", []))
        and expected.get("note", "").lower() in note.lower()
    )


async def product_tests() -> tuple[int, int]:
    passed = total = 0
    for conversation in PRODUCT_CASES:
        history, card, texts = [], None, []
        for text, expected in conversation:
            start = time.time()
            new = await structure_new_product(text, history or None, current=card, admin_texts=texts)
            got, problems, note = await asyncio.to_thread(validate_new_product, new)
            card = got or card
            texts.append(text)
            reply = product_card(got, problems, note) if got else problems[0]
            ok = _check_product(got, problems, note, expected)
            passed += ok
            total += 1
            short = " | ".join(line for line in reply.splitlines()[:7] if line)
            print(f"{'PASS' if ok else 'FAIL'} {text!r:62} {time.time() - start:4.1f}s  {short}"
                  + ("" if ok else f"\n      expected={expected}\n      got={got} problems={problems}"))
            history += [H(text), A(reply)]
    return passed, total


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
    print(f"\nBuy: {passed}/{len(CASES)} passed\n\n--- Add stock ---")
    s_passed, s_total = await stock_tests(catalog)
    print("\n--- Add product ---")
    p_passed, p_total = await product_tests()
    print(f"\nBuy: {passed}/{len(CASES)}   Add stock: {s_passed}/{s_total}   Add product: {p_passed}/{p_total} passed")


async def stock_tests(catalog) -> tuple[int, int]:
    names = {p["name"] for p in catalog.values()}
    passed = total = 0
    for text, history, expected, question in STOCK_CASES:
        if not set(expected) <= names:
            print(f"SKIP {text!r:42} (not in the store: {set(expected) - names})")
            continue
        start = time.time()
        order = validate_buy_request(await structure_stock_request(text, catalog, history=history), catalog, check_stock=False)
        got = {i.product_name: i.quantity for i in order.items}
        ok = got == expected and (bool(order.unclear) == question)
        passed += ok
        total += 1
        print(f"{'PASS' if ok else 'FAIL'} {text!r:42} {time.time() - start:4.1f}s  got={got} unclear={order.unclear!r}"
              + ("" if ok else f"  expected={expected} question={question}"))
    return passed, total


asyncio.run(main())
