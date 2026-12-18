"""Understanding step 1 (AI, once per message): the message -> one short text per product, in the
user's own words, using the earlier messages ("6 eggs and a 6-pack of water" -> ["6 eggs",
"a 6-pack of water"]). A customer's message (buy) and a staff member's (add stock) have their own prompt."""
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from nodes.llm import HISTORY, structured
from pydantic import BaseModel, Field


class ItemList(BaseModel):
    items: list[str] = Field(default_factory=list, description=(
        "One short text per product asked for, with its amount, in the customer's words, "
        "e.g. ['6 eggs', 'a 6-pack of water', '2 Milk 1%']. Empty if the message asks for no product."
    ))


_BUY_PROMPT = (
    "You read messages a customer sends to a supermarket and list the products they want to buy.\n"
    "Return one short text per product, with its amount, in the customer's own words. "
    "Don't match products, don't convert amounts, don't add products.\n"
    "Examples:\n"
    "'6 eggs and a 6-pack of water' -> ['6 eggs', 'a 6-pack of water']\n"
    "'I want 2 milk 3%, half a kilo of yellow cheese and pizza' -> ['2 milk 3%', 'half a kilo of yellow cheese', 'pizza']\n"
    "'add water' -> ['water'] (the customer adds it to their order)\n"
    "'hello' -> []\n\n"
    "The chat may start with earlier messages. List what the LAST message asks for; use the "
    "earlier messages only to understand it:\n"
    "- an answer to the store's question: the store asked 'Which milk do you want: Milk 1%, Milk 3% or "
    "Oat milk?' and the answer is '3%, 2 of them' -> ['2 Milk 3%']\n"
    "- a reference: 'the same as before', 'another one of those', 'that milk' -> the items meant, "
    "written with their amount and full name, e.g. ['2 Milk 1%', '1 Hummus']\n"
    "A product named in the last message by itself is read on its own ('I want milk' -> ['milk']).\n\n"
    "A change to an order: the message shows 'My current order' and a change. List the COMPLETE "
    "updated order: every item of the current order that stays (with its amount), changed as asked, "
    "plus what is added. E.g. current order '1 pack of Mineral water 6-pack', '2 tubs of Hummus', "
    "change 'remove the water' -> ['2 tubs of Hummus']."
)
_STOCK_PROMPT = (
    "You read messages a supermarket staff member sends to ADD products to the stock (a delivery "
    "arrived, or 'add ... to the stock') and list those products.\n"
    "Return one short text per product, with its amount, in the staff member's own words. "
    "Don't match products, don't convert amounts, don't add products.\n"
    "Examples:\n"
    "'we received 20 cartons of milk 3% and 30 kg bananas' -> ['20 cartons of milk 3%', '30 kg bananas']\n"
    "'add to the stock more meat' -> ['meat']\n"
    "'add 5 packs of butter' -> ['5 packs of butter']\n"
    "'add 20 bottles to the cola' -> ['20 bottles of cola']\n"
    "'hello' -> []; 'add 20' with no product in it or in the earlier messages -> []\n\n"
    "The chat may start with earlier messages. List what the LAST message asks for; use the "
    "earlier messages only to understand it:\n"
    "- an answer to the store's question: the store asked 'Which meat do you want: Chicken breast "
    "or Ground beef?' and the answer is 'beef' -> ['Ground beef']; the store asked 'How much?' and "
    "the answer is '10 kg' -> the product asked about, e.g. ['10 kg Ground beef']\n"
    "- only an amount, about the product of the earlier messages: the staff asked 'how much butter "
    "left?', the store answered 'Butter is out of stock.', then 'add 20' -> ['20 Butter']\n"
    "- a reference: 'the same as last time', 'more of that' -> the items meant, with their full name"
)


def _splitter(system_prompt: str):
    return structured(ItemList, ChatPromptTemplate.from_messages([("system", system_prompt), HISTORY, ("human", "{text}")]))


_split_buy = _splitter(_BUY_PROMPT)
_split_stock = _splitter(_STOCK_PROMPT)


async def split_items(text: str, history: list[BaseMessage] | None, for_stock: bool = False) -> list[str]:
    """One short text per product the message asks for (a staff member's delivery when for_stock)."""
    split = _split_stock if for_stock else _split_buy
    listed: ItemList = await split.ainvoke({"text": text, "history": history or []})
    return [item for item in listed.items if item.strip()]
