"""A follow-up question as a complete question, from the chat history: 'and on Saturday?' after a
question about Friday's hours -> 'When does the store open on Saturday?'.

The question nodes (store_info.py, stock.py) search and answer with it: the vector search and the
stock agent only see one question, so 'and on Saturday?' or 'how much is it?' alone finds nothing.
One small AI step with one job; without history the message is used as it is (no AI call).
Code checks the result:
- still a fragment ('What about Sunday?': the small model often leaves those as they are) -> a second,
  narrower AI job: the earlier question again, asked about the new thing;
- it must keep the message's own topic words, else the message is used as it is (the AI once turned
  'do you sell pizza?' into the earlier 'do you have oat milk?').
"""
import difflib
import re

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from nodes.llm import HISTORY, structured
from pydantic import BaseModel, Field


class StandaloneQuestion(BaseModel):
    question: str = Field(description="The user's last message as a complete question that can be "
                                      "understood without the chat.")


_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You rewrite the user's LAST message to a supermarket assistant as one complete question that "
        "can be understood without the earlier chat. The earlier messages are only there to explain "
        "what the last message refers to ('it', 'they', 'there', 'and ...?', 'what about ...?').\n"
        "- Add only what the last message refers to; keep its own question (what it asks about).\n"
        "- A message that only names something ('and X?', 'what about X?', 'how about X?') is never "
        "complete: it asks the earlier question again, about X. Always rewrite it.\n"
        "- If the last message is already a complete question, or starts a new topic, return it "
        "unchanged: never mix in an earlier topic.\n"
        "- Don't answer it, and don't add facts.\n\n"
        "Examples:\n"
        "Earlier: 'Do you accept credit cards?' / 'Yes, all major cards.'  Last: 'and cash?' -> "
        "'Do you accept cash?'\n"
        "Earlier: 'Do you have bananas?' / 'Yes, 45 kg in stock.'  Last: 'what do they cost?' -> "
        "'What do the bananas cost?'\n"
        "Earlier: 'How much is the cola?' / 'Cola 1.5L costs 8.90 NIS.'  Last: 'and the zero?' -> "
        "'How much is Cola Zero?'\n"
        "Earlier: 'Is the store open on holidays?' / 'Yes, 08:00 to 14:00.'  Last: 'what about Passover?' -> "
        "'Is the store open on Passover?'\n"
        "Earlier: 'Do you have cola?' / 'Yes.'  Last: 'When do you close today?' -> "
        "'When do you close today?' (a new topic: unchanged)"
    )),
    HISTORY,
    ("human", "Last message: {text}"),
])

_rewriter = structured(StandaloneQuestion, _PROMPT)

# The second try, for a fragment: one narrower job, given only the earlier question
_ABOUT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Write the earlier question again, asking it about the new thing instead. Change only what the "
        "new thing replaces; keep everything else of the earlier question.\n"
        "Examples:\n"
        "Earlier question: 'Do you accept credit cards?'  New: 'and cash?' -> 'Do you accept cash?'\n"
        "Earlier question: 'Is the store open on holidays?'  New: 'what about Passover?' -> "
        "'Is the store open on Passover?'\n"
        "Earlier question: 'How much is the cola?'  New: 'and the zero?' -> 'How much is Cola Zero?'"
    )),
    ("human", "Earlier question: {previous}\nNew: {text}"),
])
_about = structured(StandaloneQuestion, _ABOUT_PROMPT)

_FRAGMENT = re.compile(r"^\s*(?:and|what about|how about)\b", re.I)

# Words a rewrite may replace ('it' -> 'the hummus', 'what about' -> 'when does the store open')
_FILLER = {
    "a", "an", "the", "and", "or", "but", "so", "what", "about", "how", "much", "many", "is", "are", "was",
    "it", "its", "they", "them", "their", "there", "that", "this", "these", "those", "do", "does", "did",
    "you", "your", "we", "our", "i", "me", "my", "can", "could", "will", "would", "on", "in", "at", "of",
    "for", "to", "with", "then", "also", "too", "please", "one", "ones", "any", "have", "has", "got",
}


def _topic_words(text: str) -> list[str]:
    """The words that say what a message is about: 'and on saturday?' -> ['saturday'],
    'and the 3%?' -> ['3%'], 'how much is it?' -> []."""
    return [w for w in re.findall(r"[a-z0-9%.]+", text.lower()) if w.strip(".") and w not in _FILLER]


def _keeps_topic(question: str, text: str) -> bool:
    """Every topic word of the message is in the rewrite (spelling fixes and plurals allowed)."""
    rewritten = re.findall(r"[a-z0-9%.]+", question.lower())
    return all(difflib.get_close_matches(w, rewritten, n=1, cutoff=0.8) for w in _topic_words(text))


def _last_question(history: list[BaseMessage]) -> str | None:
    """The user's last message before this one."""
    return next((m.content for m in reversed(history) if m.type == "human"), None)


async def _ask(chain, inputs: dict) -> str:
    """One AI rewrite; '' when it fails."""
    try:
        return (await chain.ainvoke(inputs)).question.strip()
    except Exception:
        return ""


async def standalone_question(text: str, history: list[BaseMessage] | None) -> str:
    """The message as a complete question. Unchanged without history, when the AI fails, or when
    the rewrite lost the message's own topic."""
    if not history:
        return text
    question = await _ask(_rewriter, {"text": text, "history": history})
    previous = _last_question(history)
    if _FRAGMENT.match(question or text) and previous:  # still not a complete question: the narrower job
        question = await _ask(_about, {"previous": previous, "text": text})
    return question if question and _keeps_topic(question, text) else text
