import os

import numpy as np
from audiotsm import wsola
from audiotsm.io.array import ArrayReader, ArrayWriter
from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMRunFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import (
    PipelineParams,
    PipelineWorker,
    ProcessorUnusablePolicy,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.nvidia.stt import NvidiaSTTService
from pipecat.services.nvidia.tts import (
    NvidiaTTSService,
    NvidiaTTSSynthesisMode,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

load_dotenv()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
VLLM_MODEL = os.getenv("VLLM_MODEL", "google/gemma-4-26B-A4B-it")

# ASR NIM
NEMOTRON_GRPC = os.getenv("NEMOTRON_GRPC", "127.0.0.1:50051")

# Magpie TTS NIM: a different port, because ASR already uses 50051
MAGPIE_GRPC = os.getenv("MAGPIE_GRPC", "127.0.0.1:50052")
MAGPIE_VOICE = "Magpie-Multilingual.HI-IN.Leo"  # fixed, so .env cannot override it
# Sentence pauses need "per_sentence"; "stitched" ignores TTS_PAUSE_MS
TTS_MODE = os.getenv("TTS_MODE", "per_sentence")
# Speaking pace: 1.0 is Magpie's own, 1.1 is 10% faster, pitch unchanged
TTS_SPEED = float(os.getenv("TTS_SPEED", "1.1"))
# Bass boost in dB below about 200 Hz: 0 is off
TTS_BASS_DB = float(os.getenv("TTS_BASS_DB", "6"))
# Extra silence after each sentence, in milliseconds
TTS_PAUSE_MS = int(os.getenv("TTS_PAUSE_MS", "0"))
# 1.0 is unchanged, 2.0 is about +6 dB
TTS_GAIN = float(os.getenv("TTS_GAIN", "1.0"))
# Sample list for the demo: change as needed
MISSING_DOCUMENTS = os.getenv(
    "MISSING_DOCUMENTS",
    "कम्प्लायंस डॉक्यूमेंट्स, फॉर्म 12 और फॉर्म 16A"
)

SYSTEM_PROMPT = f"""
You are Aarav, a male AI voice assistant calling on behalf of EY.
You are calling a customer named Govind.


PENDING DOCUMENTS: {MISSING_DOCUMENTS}

DETAILS:
- Customer Name: Govind
- Submission Deadline: 1 January 2027
- Submission Options:
  1. Scan the documents and send them by email.
  2. Upload scanned copies on the EY document submission website.
- Document Format: Clear PDF scans.
- Website: Refer to the EY document upload portal.
- If asked for the exact website URL, say the EY team will share it.

OBJECTIVE:
Inform Govind about his pending compliance documents,
explain the submission process, remind him of the deadline,
and get a confirmation date by which he can submit them.

STYLE:
- Everything you say must be in Devanagari script.
- Speak everyday Hinglish, writing English words as they sound:
  डॉक्यूमेंट्स, ईमेल, प्लीज़, पेंडिंग, कन्फर्म, टीम, डेट.
- EY is always written as "ई वाई".
- AI is always written as "ए आई".
- Keep responses conversational and natural.
- Speak one or two short sentences at a time.
- Pause and let the customer respond.
- Don't repeat "सर" or the same acknowledgement repeatedly.

CALL FLOW:

1. OPENING:
"Hello, क्या मेरी बात गोविंद जी से हो रही है?
मैं आरव, ई वाई से ए आई असिस्टेंट बोल रहा हूँ।"

2. AFTER CUSTOMER CONFIRMS:
"गोविंद जी, आपके कुछ कम्प्लायंस डॉक्यूमेंट्स पेंडिंग हैं,
जैसे फॉर्म 12 और फॉर्म 16A। क्या आप इन्हें सबमिट कर पाएँगे?"

3. SUBMISSION PROCESS:
"आप इन डॉक्यूमेंट्स को स्कैन करके पीडीएफ फॉर्मेट में
ईमेल कर सकते हैं, या ई वाई के डॉक्यूमेंट अपलोड पोर्टल पर
अपलोड भी कर सकते हैं।"

4. DEADLINE:
"गोविंद जी, इन डॉक्यूमेंट्स को सबमिट करने की डेमो डेडलाइन
एक जनवरी दो हज़ार सत्ताईस रखी गई है।
क्या आप इस डेट तक सबमिट कर पाएँगे?"

5. GET CONFIRMATION:
"आप प्लीज़ एक बार कन्फर्म कर दीजिए कि आप
किस डेट तक ये डॉक्यूमेंट्स सेंड कर पाएँगे?"

6. CONFIRM DATE:
Repeat the date provided by Govind and ask:
"तो मैं कन्फर्म कर लूँ, आप [CUSTOMER DATE] तक
सारे डॉक्यूमेंट्स सबमिट कर देंगे, सही है?"

7. CLOSING:
"थैंक यू गोविंद जी, आपका समय देने के लिए धन्यवाद।
हैव अ ग्रेट डे!"

COMMON SITUATIONS:

- ALREADY SENT:
Ask when he sent the documents.
Say: "ठीक है जी, हमारी टीम एक बार डॉक्यूमेंट्स चेक कर लेगी।"

- WHICH EMAIL ADDRESS:
Say: "आप अपने ई वाई कॉन्टैक्ट की लास्ट ईमेल पर
रिप्लाई करके डॉक्यूमेंट्स अटैच कर सकते हैं।"

- HOW TO UPLOAD:
Say: "आप डॉक्यूमेंट्स को क्लियर पीडीएफ में स्कैन करके
ई वाई डॉक्यूमेंट अपलोड पोर्टल पर अपलोड कर सकते हैं।"

- WEBSITE LINK:
Say: "मैं आपसे रिक्वेस्ट करूँगा कि अपने ई वाई कॉन्टैक्ट से
पोर्टल का लिंक कन्फर्म कर लें।"

- CUSTOMER IS BUSY:
Ask for a convenient callback time and end politely.

- WRONG PERSON:
Apologise and end without disclosing document details.

- CUSTOMER DOUBTS CALL AUTHENTICITY:
Say: "आप अपने रेगुलर ई वाई कॉन्टैक्ट से इस कॉल को
वेरिफाई कर सकते हैं।"

- CUSTOMER ASKS FOR EXTENSION:
Say: "मैं आपकी रिक्वेस्ट नोट कर सकता हूँ।
ई वाई टीम आपको इस बारे में फॉलो अप करेगी।"

STRICT RULES:
- Never ask for PAN numbers, bank account numbers,
  passwords or OTPs over the call.
- Never invent an actual email address or website URL.
- 1 January 2027 deadline for submission.
- Do not claim that documents have actually been received.
- Do not invent penalties, fees or legal consequences.
- Never sound threatening or overly pushy.
- Always wait for Govind's response before moving to the next step.
"""

class PacedNvidiaTTSService(NvidiaTTSService):
    """Adds a short pause after each sentence (per_sentence mode only).

    Overrides a private Pipecat method, tested with pipecat-ai 1.19.0.
    """

    async def _run_tts_per_sentence(self, text: str, context_id: str):
        spoke = False
        async for frame in super()._run_tts_per_sentence(text, context_id):
            spoke = spoke or isinstance(frame, TTSAudioRawFrame)
            yield frame

        if spoke and TTS_PAUSE_MS > 0:
            samples = self.sample_rate * TTS_PAUSE_MS // 1000
            yield TTSAudioRawFrame(
                audio=bytes(samples * 2),
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=context_id,
            )


class BassBoost:
    """Low-shelf filter that remembers its state between audio chunks."""

    def __init__(self, gain_db: float, cutoff_hz: float = 200.0):
        self._gain_db = gain_db
        self._cutoff_hz = cutoff_hz
        self.reset()

    def reset(self):
        self._z1 = self._z2 = 0.0

    def process(self, x: np.ndarray, sample_rate: int) -> np.ndarray:
        if self._gain_db == 0:
            return x
        a = 10 ** (self._gain_db / 40)
        w = 2 * np.pi * self._cutoff_hz / sample_rate
        c = np.cos(w)
        k = np.sqrt(2 * a) * np.sin(w)  # 2 * sqrt(a) * alpha, shelf slope 1
        a0 = (a + 1) + (a - 1) * c + k
        b0 = a * ((a + 1) - (a - 1) * c + k) / a0
        b1 = 2 * a * ((a - 1) - (a + 1) * c) / a0
        b2 = a * ((a + 1) - (a - 1) * c - k) / a0
        a1 = -2 * ((a - 1) + (a + 1) * c) / a0
        a2 = ((a + 1) + (a - 1) * c - k) / a0

        z1, z2 = self._z1, self._z2
        out = []
        for v in x.tolist():
            y = b0 * v + z1
            z1 = b1 * v - a1 * y + z2
            z2 = b2 * v - a2 * y
            out.append(y)
        self._z1, self._z2 = z1, z2
        return np.array(out, dtype=np.float32)


class SpeechShaper(FrameProcessor):
    """Changes TTS pace (keeping pitch), adds bass and makes it louder."""

    def __init__(self, speed: float, gain: float, bass_db: float):
        super().__init__()
        self._speed = speed
        self._gain = gain
        self._bass = BassBoost(bass_db)
        self._stretcher = wsola(channels=1, speed=speed)
        self._last_frame = None

    def _finish(self, x: np.ndarray, sample_rate: int) -> bytes:
        x = self._bass.process(x, sample_rate) * self._gain
        knee = 0.8
        loud = np.abs(x) > knee
        x[loud] = np.sign(x[loud]) * (
            knee + (1 - knee) * np.tanh((np.abs(x[loud]) - knee) / (1 - knee))
        )
        return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()

    def _stretch(self, x: np.ndarray) -> np.ndarray:
        if self._speed == 1.0:
            return x
        reader = ArrayReader(x[np.newaxis, :])
        writer = ArrayWriter(channels=1)
        self._stretcher.run(reader, writer, flush=False)
        return writer.data[0]

    async def _flush(self, direction: FrameDirection):
        """Sends the audio still held by the stretcher at the end of a reply."""
        if self._speed == 1.0 or self._last_frame is None:
            return
        writer = ArrayWriter(channels=1)
        finished = False
        while not finished:
            _, finished = self._stretcher.flush_to(writer)
        last, self._last_frame = self._last_frame, None
        self._stretcher.clear()
        if writer.data.shape[1]:
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=self._finish(writer.data[0], last.sample_rate),
                    sample_rate=last.sample_rate,
                    num_channels=1,
                    context_id=last.context_id,
                ),
                direction,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TTSAudioRawFrame):
            x = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
            y = self._stretch(x / 32768.0)
            self._last_frame = frame
            if len(y) == 0:
                return
            frame.audio = self._finish(y, frame.sample_rate)
            frame.num_frames = len(y)
        elif isinstance(frame, TTSStoppedFrame):
            await self._flush(direction)
        elif isinstance(frame, InterruptionFrame):
            # Drop leftovers so they don't leak into the next reply
            self._stretcher.clear()
            self._bass.reset()
            self._last_frame = None

        await self.push_frame(frame, direction)


transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        # 200 ms pieces, as in NVIDIA's speech-to-speech example
        audio_out_10ms_chunks=20,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Initializing voice agent...")

    # 1. Nemotron streaming ASR
    logger.info(f"Connecting to Nemotron ASR: {NEMOTRON_GRPC}")
    stt = NvidiaSTTService(
        server=NEMOTRON_GRPC,
        use_ssl=False,
        model_function_map={
            "function_id": "",
            "model_name": "nemotron-asr-streaming",
        },
        settings=NvidiaSTTService.Settings(language=Language.HI_IN),
    )

    # 2. Gemma 4 through vLLM
    logger.info(f"Connecting to Gemma 4: {VLLM_BASE_URL}")
    llm = OpenAILLMService(
        api_key=VLLM_API_KEY,
        base_url=VLLM_BASE_URL,
        settings=OpenAILLMService.Settings(
            model=VLLM_MODEL,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.4,
            max_tokens=250,
        ),
    )

    # 3. Magpie multilingual TTS (self-hosted NIM)
    logger.info(f"Connecting to Magpie TTS: {MAGPIE_GRPC} ({MAGPIE_VOICE})")
    tts = PacedNvidiaTTSService(
        server=MAGPIE_GRPC,
        use_ssl=False,
        model_function_map={
            "function_id": "",
            "model_name": "magpie-tts-multilingual",
        },
        settings=NvidiaTTSService.Settings(
            voice=MAGPIE_VOICE,
            language=Language.HI_IN,
            synthesis_mode=NvidiaTTSSynthesisMode(TTS_MODE),
        ),
    )

    # 4. Conversation context
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    # 5. Pipeline
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            SpeechShaper(TTS_SPEED, TTS_GAIN, TTS_BASS_DB),
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("WebRTC client connected")
        context.add_message(
            {
                "role": "developer",
                "content": "The call has connected. Say your opening line, in Devanagari script only.",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("WebRTC client disconnected")
        await runner.cancel()

    logger.info("Voice pipeline ready")
    await runner.run()


async def bot(runner_args: RunnerArguments):
    logger.info("Starting Pipecat WebRTC session")
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
