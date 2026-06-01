import os
import json
import aiosqlite
import chainlit as cl
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
DB_PATH = "memory.db"


SYSTEM_PROMPT = """
You are a helpful AI assistant.
Be clear, practical, and conversational.
Remember useful long-term user preferences when they explicitly say things like:
'remember this', 'from now on', or 'my preference is'.
"""


async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            content TEXT NOT NULL
        )
        """)
        await db.commit()


async def get_memories(user_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "SELECT content FROM memories WHERE user_id = ?",
            (user_id,)
        )
        rows = await cursor.fetchall()
        return [row[0] for row in rows]


async def save_memory(user_id: str, content: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO memories (user_id, content) VALUES (?, ?)",
            (user_id, content)
        )
        await db.commit()


def should_save_memory(text: str) -> bool:
    triggers = [
        "remember that",
        "remember this",
        "from now on",
        "my preference is",
        "i prefer",
        "save this"
    ]
    return any(t in text.lower() for t in triggers)


@cl.on_chat_start
async def on_chat_start():
    await init_db()

    cl.user_session.set("history", [])

    await cl.Message(
        content="Hey! I’m ready. I can remember preferences, stream replies, and keep context during the chat."
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    user_id = "default_user"

    history = cl.user_session.get("history") or []
    memories = await get_memories(user_id)

    if should_save_memory(message.content):
        await save_memory(user_id, message.content)

    memory_text = "\n".join(f"- {m}" for m in memories)

    input_messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + f"\n\nKnown user memories:\n{memory_text}"
        },
        *history,
        {
            "role": "user",
            "content": message.content
        }
    ]

    msg = cl.Message(content="")
    await msg.send()

    full_reply = ""

    stream = await client.responses.create(
        model="gpt-4.1-mini",
        input=input_messages,
        stream=True,
    )

    async for event in stream:
        if event.type == "response.output_text.delta":
            full_reply += event.delta
            await msg.stream_token(event.delta)

    await msg.update()

    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": full_reply})

    cl.user_session.set("history", history[-20:])