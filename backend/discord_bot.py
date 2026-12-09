import asyncio

import discord

from nodes.request_classification import classify_request
from chat import get_reply

intents = discord.Intents.default()
intents.message_content = True  # must also be enabled in the Developer Portal
client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print(f"Discord bot logged in as {client.user}")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    print(message.author)

    async with message.channel.typing():
        try:
            # Run in a thread so a slow LLM call doesn't block the API or the bot
            # reply = await asyncio.to_thread(
            #     get_reply, str(message.author.id), message.content
            # )
            reply_structure = await asyncio.to_thread(
                classify_request, message.content
            )
            print(reply_structure)
            reply = str(reply_structure.request_type)
        except Exception as e:
            reply = f"Error talking to the assistant: {e}"

    # Discord messages are limited to 2000 characters
    reply = reply or "(empty reply)"
    for i in range(0, len(reply), 2000):
        await message.channel.send(reply[i : i + 2000])
