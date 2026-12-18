"""Understanding step 3 (AI, per item): how much, knowing the product
("a 6-pack of water" -> 1 pack, "half a kilo of cheese" -> 0.5 kg). Code converts it later (validate.py)."""
from langchain_core.prompts import ChatPromptTemplate
from nodes.llm import structured
from nodes.shared.packaging import described
from pydantic import BaseModel, Field


class Amount(BaseModel):
    amount: float = Field(gt=0, description="How many, as a number: 'two' -> 2, 'half' -> 0.5, 'a dozen' -> 12. 1 if no amount is said.")
    unit_word: str | None = Field(default=None, description=(
        "What the amount counts: a weight or volume ('kg', 'g', 'liter'), a container ('carton', 'pack', "
        "'bottle', 'bag') or the pieces inside ('eggs', 'pitas'). null if only the product is named."
    ))


_AMOUNT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Read the amount of one item of a supermarket order. The product is already known.\n"
        "amount: the number the customer asked for. unit_word: what that number counts.\n"
        "A number that is part of the product's NAME is not an amount: for 'Mineral water 6-pack', "
        "'a 6-pack of water' -> amount 1, unit_word 'pack'; for 'Eggs L (12)', 'eggs' -> amount 1, "
        "unit_word null.\n"
        "Examples:\n"
        "'6 eggs' -> 6, 'eggs'\n"
        "'2 cartons of eggs' -> 2, 'cartons'\n"
        "A number BEFORE a container word counts containers, also when the word is written singular: "
        "'40 bag of maku' -> 40, 'bag' (40 bags, even if one bag holds 40)\n"
        "'2 dozen eggs' -> 24, 'eggs' (a dozen is 12)\n"
        "'half a kilo of yellow cheese' -> 0.5, 'kg'\n"
        "'500 g cheese' -> 500, 'g'\n"
        "'2 milk 3%' -> 2, null\n"
        "'cola' -> 1, null"
    )),
    ("human", "Product: {product}\nItem: {item}"),
])

_amount = structured(Amount, _AMOUNT_PROMPT)


async def read_amount(item: str, product: dict) -> Amount:
    """The number in the item and the word it counts, for this product."""
    return await _amount.ainvoke({"item": item, "product": described(product)})
