"""Buy, add-stock, add-product and classification understanding test: real AI steps + validation, compared with what's expected.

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
from nodes.classify.answer import classify_answer  # noqa: E402
from nodes.classify.request import classify_request  # noqa: E402
from nodes.buy.understand import structure_buy_request, structure_stock_request  # noqa: E402
from nodes.buy.models import BuyRequest, OrderItem  # noqa: E402
from nodes.buy.validate import validate_buy_request  # noqa: E402
from nodes.add_product.card import product_card  # noqa: E402
from nodes.add_product.checks import validate_new_product  # noqa: E402
from nodes.add_product.read import structure_new_product  # noqa: E402
from nodes.questions.standalone import standalone_question  # noqa: E402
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
    # Maku comes in a bag of 40: a number before 'bag' counts bags, even written singular
    ("add to the stoke 40 bag of maku", None, {"Maku": 40}, False),
    ("add a bag of maku", None, {"Maku": 1}, False),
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
    # a change without packaging words keeps the size ('we have 12' once made it a pack of 12 g)
    [("add a new product: oat biscuits, a pack of 200 g", {"ready": False, "ask": ["price", "stock"]}),
     ("price 6.5", {"ready": False, "ask": ["stock"], "card": {"price": 6.5, "container_amount": 200, "unit": "g"}}),
     ("we have 12", {"ready": True, "card": {"price": 6.5, "container": "pack", "container_amount": 200, "unit": "g",
                                            "starting_stock": 12}})],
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


# Classify the request (classify node): (message, history, expected type)
CARD_Q = [H("add pepsi to the store"), A("New product: Pepsi\n- Price: missing\nWhat is the price, in NIS?")]
STOCK_Q = [H("add more meat to the stock"), A("Which meat do you want: Ground beef or Chicken breast?")]
REQUEST_CASES = [
    ("I want 2 milk 3% and 1 kg bananas", None, "buy"),
    ("could I get a pizza delivered?", None, "buy"),
    ("can I order 3 hummus?", None, "buy"),
    ("1%", MILK_Q, "buy"),  # an answer continues the same type
    ("we received 20 cartons of milk 3%", None, "add_stock"),
    ("add 10 kg bananas to the stock", None, "add_stock"),
    ("beef", STOCK_Q, "add_stock"),
    ("add a new product: almond milk, 14.90 per 1 liter carton", None, "add_product"),
    ("we now sell mango, 12.90 per kilo", None, "add_product"),
    ("4.90", CARD_Q, "add_product"),
    ("add info: the store manager's name is Dan", None, "add_info"),
    ("remember that we close at 14:00 on Fridays", None, "add_info"),
    ("when do you open on Friday?", None, "get_info"),
    ("where is the store?", None, "get_info"),
    ("do you deliver on Saturday?", None, "get_info"),
    ("what's your name?", None, "get_info"),
    # any question about the products is not get_info
    ("do you sell pizza?", None, "stock_question"),
    ("what is the price of the oat milk?", None, "stock_question"),
    ("how big is a bag of rice?", None, "stock_question"),
    ("do you have oat milk?", None, "stock_question"),
    ("how much ketchop left?", None, "stock_question"),
    ("how much is the hummus?", None, "stock_question"),
]

# Classify the answer to an order (classify_answer): (answer, expected intent)
ORDER_SHOWN = "- 2 x Milk 3% (carton of 1 liter): 6.90 NIS / carton = 13.80 NIS\nTotal: 13.80 NIS"
ORDER_ANSWER_CASES = [
    ("continue", "confirm"), ("yes please, go ahead", "confirm"), ("looks good", "confirm"),
    ("cancel", "cancel"), ("forget it, I don't want anything", "cancel"),
    ("add 2 hummus", "change"), ("no, I wanted milk 1%", "change"), ("also a cola please", "change"),
    ("undo", "undo"), ("I was wrong, go back", "undo"),
    ("when do you close today?", "other"), ("is there cola?", "other"),
]

# Classify the answer to a product card (classify_product_answer): (answer, card shown, expected intent)
PRODUCT_ANSWER_CASES = [
    ("no", "missing", "cancel"), ("forget it, I don't want to add it", "missing", "cancel"), ("cancel", "complete", "cancel"),
    ("the price is 7.90 and we have 12", "missing", "change"), ("category drinks", "complete", "change"),
    ("make it a bottle of 1.5 liter", "complete", "change"), ("we have 20", "missing", "change"),
    # the stock answer the card asks for, in different words
    ("we have 12", "no stock", "change"), ("there are 12 in stock", "no stock", "change"),
    ("12 in stock", "no stock", "change"), ("15", "no stock", "change"), ("none right now", "no stock", "change"),
    ("price 6.5", "missing", "change"), ("rename it to Speed milk light", "complete", "change"),
    ("yes, save it", "complete", "confirm"), ("looks good", "complete", "confirm"),
    ("when do you close today?", "missing", "other"), ("do you have oat milk?", "complete", "other"),
]
# A follow-up made a complete question (standalone_question): (message, history, words it must have
# (a tuple = any one of them), words it must NOT have). Worded unlike the prompt's examples.
FRIDAY = [H("when do you open on friday?"), A("Friday: 07:00 to 14:00.")]
OAT = [H("do you have oat milk?"), A("Yes: Oat milk, 1 liter cartons, 12 in stock.")]
FOLLOWUP_CASES = [
    ("and on saturday?", FRIDAY, ["saturday", ("open", "hour", "close")], []),
    ("how much is it?", OAT, ["oat milk", ("price", "cost", "how much")], []),
    ("is it in stock?", [H("how much is the hummus?"), A("Hummus costs 8.90 NIS per tub.")],
     ["hummus", ("stock", "available", "have")], []),
    ("and the 3%?", [H("how much is milk 1%?"), A("Milk 1% costs 6.90 NIS per carton.")],
     ["milk", "3%", ("price", "cost", "how much")], []),
    ("what about sunday?", FRIDAY, ["sunday", ("open", "hour", "close")], ["friday"]),
    # a new topic keeps its own question
    ("where is the store?", FRIDAY, ["where"], ["friday", "open"]),
    ("do you sell pizza?", OAT, ["pizza"], ["oat"]),
    # no history: unchanged, no AI call
    ("and on saturday?", None, ["and on saturday?"], []),
]
CARD_INCOMPLETE = {"name": "Speed milk", "category": "Dairy", "price": None, "container": "carton",
                   "container_amount": 1.0, "unit": "liter", "starting_stock": None, "guessed": ["category", "packaging"]}
# The problems as validate_new_product writes them (nodes/add_product/checks.py)
ASK_PRICE = "What is the price, in NIS?"
ASK_STOCK = "How many are in stock now? (write e.g. 'we have 20', or 'none')"
CARDS = {  # card shown -> (card, its problems)
    "missing": (CARD_INCOMPLETE, [ASK_PRICE, ASK_STOCK]),
    "no stock": ({**CARD_INCOMPLETE, "price": 7.9}, [ASK_STOCK]),
    "complete": ({**CARD_INCOMPLETE, "price": 7.9, "starting_stock": 12, "guessed": []}, []),
}


async def classify_tests() -> list[tuple[str, int, int]]:
    """The three classifiers; returns (section, passed, total) per section."""
    results = []

    passed = 0
    for text, history, expected in REQUEST_CASES:
        start = time.time()
        got = await asyncio.to_thread(classify_request, text, history)
        passed += got == expected
        print(f"{'PASS' if got == expected else 'FAIL'} request {text!r:58} {time.time() - start:4.1f}s  -> {got}"
              + ("" if got == expected else f"  expected={expected}"))
    results.append(("Request type", passed, len(REQUEST_CASES)))

    passed = 0
    for answer, expected in ORDER_ANSWER_CASES:
        got = await classify_answer(answer, ORDER_SHOWN)
        passed += got == expected
        print(f"{'PASS' if got == expected else 'FAIL'} order answer {answer!r:45} -> {got}"
              + ("" if got == expected else f"  expected={expected}"))
    results.append(("Order answer", passed, len(ORDER_ANSWER_CASES)))

    passed = 0
    for answer, card_shown, expected in PRODUCT_ANSWER_CASES:
        card, problems = CARDS[card_shown]
        got = await classify_answer(answer, product_card(card, problems), shown="product")  # as classify_product_answer does
        passed += got == expected
        print(f"{'PASS' if got == expected else 'FAIL'} card answer {answer!r:45} {card_shown:8} -> {got}"
              + ("" if got == expected else f"  expected={expected}"))
    results.append(("Product answer", passed, len(PRODUCT_ANSWER_CASES)))
    return results


async def followup_tests() -> tuple[int, int]:
    passed = 0
    for text, history, must, must_not in FOLLOWUP_CASES:
        start = time.time()
        got = await standalone_question(text, history)
        low = got.lower()
        ok = (all(any(w in low for w in (m if isinstance(m, tuple) else (m,))) for m in must)
              and not any(w in low for w in must_not))
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} follow-up {text!r:24} {time.time() - start:4.1f}s  -> {got!r}"
              + ("" if ok else f"  must={must} must_not={must_not}"))
    return passed, len(FOLLOWUP_CASES)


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
    print("\n--- Classify ---")
    classified = await classify_tests()
    print("\n--- Follow-up questions ---")
    f_passed, f_total = await followup_tests()
    print(f"\nBuy: {passed}/{len(CASES)}   Add stock: {s_passed}/{s_total}   Add product: {p_passed}/{p_total}   "
          + "   ".join(f"{name}: {ok}/{total}" for name, ok, total in classified)
          + f"   Follow-up: {f_passed}/{f_total}   passed")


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


if __name__ == "__main__":
    asyncio.run(main())
