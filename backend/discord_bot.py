import discord
from graph.run import run_graph
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

intents = discord.Intents.default()
intents.message_content = True  # must also be enabled in the Developer Portal
client = discord.Client(intents=intents)


# ---------- buttons (the graph's payment_node asks for them) ----------
# Clicks are handled by the global on_interaction listener below, not by per-button callbacks.
# Everything needed is in the button's custom_id: "btn:<button>:<user_id>:<interaction_id>",
# so buttons keep working after the bot restarts (the graph is saved by the checkpointer).

BUTTON_PREFIX = "btn"
_STYLES = {"pay": discord.ButtonStyle.success, "confirm": discord.ButtonStyle.success, "cancel": discord.ButtonStyle.danger}


def make_custom_id(button: str, user_id: int, interaction_id: str) -> str:
    return f"{BUTTON_PREFIX}:{button}:{user_id}:{interaction_id}"  # Discord limit: 100 chars


def parse_custom_id(custom_id: str) -> tuple[str, int, str] | None:
    """(button, user_id, interaction_id), or None if it isn't one of our buttons."""
    parts = custom_id.split(":")
    if len(parts) != 4 or parts[0] != BUTTON_PREFIX:
        return None
    return parts[1], int(parts[2]), parts[3]


async def send_buttons(channel, question: str, buttons: list[str], user_id: int, interaction_id: str):
    """Send the question with its buttons under it."""
    view = discord.ui.View(timeout=None)
    for button in buttons:
        view.add_item(discord.ui.Button(
            label=button.capitalize(),
            style=_STYLES.get(button, discord.ButtonStyle.secondary),
            custom_id=make_custom_id(button, user_id, interaction_id),
        ))
    await channel.send(question[:2000], view=view)


def _disabled_view(message: discord.Message) -> discord.ui.View:
    """The message's buttons, all disabled."""
    view = discord.ui.View.from_message(message, timeout=None)
    for item in view.children:
        item.disabled = True
    return view


@client.event
async def on_interaction(interaction: discord.Interaction):
    """Global listener: every button click on the bot's messages comes here."""
    if interaction.type != discord.InteractionType.component:
        return
    parsed = parse_custom_id(interaction.data.get("custom_id", ""))
    if parsed is None:
        return
    button, user_id, interaction_id = parsed

    if interaction.user.id != user_id:
        await interaction.response.send_message("This is not your order.", ephemeral=True)
        return
    # answer Discord within 3s: disable the buttons so they can't be clicked twice
    await interaction.response.edit_message(view=_disabled_view(interaction.message))
    await run_and_reply(interaction.channel, user_id, {"button": button}, interaction_id)


# ---------- messages ----------


async def send_long(channel, text: str):
    """Send text, split into 2000-char chunks (Discord's limit)."""
    text = text or "(empty reply)"
    for i in range(0, len(text), 2000):
        await channel.send(text[i : i + 2000])


async def run_and_reply(channel, user_id: int, text: str | dict, interaction_id: str | None = None,
                        history: list[BaseMessage] | None = None):
    """Run (or resume) the graph and send its reply.

    If the graph paused with buttons (payment_node), the question is sent with the buttons;
    a click comes back through on_interaction with the interaction id from the button.
    """
    async with channel.typing():
        try:
            reply = await run_graph(user_id, text, channel.id, interaction_id, history=history)
        except Exception as e:
            reply = f"Error talking to the assistant: {e}"

    if isinstance(reply, dict) and reply.get("buttons"):  # paused: waiting for a click
        await send_buttons(channel, reply["question"], reply["buttons"], user_id, reply["interaction_id"])
    elif isinstance(reply, dict):
        await send_long(channel, reply.get("question", str(reply)))
    else:
        await send_long(channel, reply)


@client.event
async def on_ready():
    print(f"Discord bot logged in as {client.user}")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    history = await recent_messages(message)
    await run_and_reply(message.channel, message.author.id, message.content, history=history)


HISTORY_EXCHANGES = 3  # how many earlier request + reply pairs the graph gets, for context


async def recent_messages(message: discord.Message) -> list[BaseMessage]:
    """The user's last HISTORY_EXCHANGES requests that the bot answered, each followed by the
    bot's reply: [HumanMessage, AIMessage, ...], oldest first, without the current message.

    A request with no bot reply after it is skipped. A reply sent in several Discord messages
    (send_long) is joined back into one AIMessage. Other users' messages are ignored.
    """
    pairs: list[tuple[HumanMessage, AIMessage]] = []
    reply_parts: list[str] = []  # bot messages seen since the last user message (newest first)
    async for m in message.channel.history(limit=50, before=message):  # newest first
        if m.author == client.user and m.content:
            reply_parts.append(m.content)
        elif m.author.id == message.author.id and m.content and reply_parts:  # an answered request
            pairs.append((HumanMessage(m.content), AIMessage("\n".join(reversed(reply_parts)))))
            reply_parts = []
            if len(pairs) == HISTORY_EXCHANGES:
                break
        # the user's requests with no reply after them are skipped
    return [msg for pair in reversed(pairs) for msg in pair]
