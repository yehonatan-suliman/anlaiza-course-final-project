import discord

from graph import run_graph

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


async def run_and_reply(channel, user_id: int, text: str | dict, interaction_id: str | None = None):
    """Run (or resume) the graph and send its reply.

    If the graph paused with buttons (payment_node), the question is sent with the buttons;
    a click comes back through on_interaction with the interaction id from the button.
    """
    async with channel.typing():
        try:
            reply = await run_graph(user_id, text, channel.id, interaction_id)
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
    await run_and_reply(message.channel, message.author.id, message.content)
