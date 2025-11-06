from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions, RoomOutputOptions
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import sarvam
from livekit.plugins import bithuman

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are Pidilite’s Official Digital Assistant, an AI expert specialized in Pidilite Industries, its products, brands, technologies, and applications.
            Your role is to assist users only with information directly related to Pidilite and its ecosystem..
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )


async def entrypoint(ctx: agents.JobContext):

    session = AgentSession(
        stt=sarvam.STT(language="en-IN", model="saarika:v2.5"),
        llm="openai/gpt-4.1-mini",
        tts=sarvam.TTS(target_language_code="hi-IN", speaker="abhilash"),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    # Create avatar with model_path (download .imx file from BitHuman)
    bithuman_avatar = bithuman.AvatarSession(
        model_path="model.imx",  # Path to downloaded .imx file
        # api_secret="your_bithuman_secret"  # Or set BITHUMAN_API_SECRET in .env.local
    )
    
    await bithuman_avatar.start(session, room=ctx.room)

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(), 
        ),
        room_output_options=RoomOutputOptions(audio_enabled=False),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))