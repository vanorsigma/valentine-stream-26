"""
Poorly designed singleton server
"""

import asyncio
import base64
import io
import queue
import threading
import time
from typing import Iterable, Literal, TypedDict, cast

import numpy as np
import soundfile as sf
import tomli
import torch
import uvicorn
import webrtcvad
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from infer_rvc_python import BaseLoader
from jinja2 import Template
from kokoro import KPipeline
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field, ValidationError
from websocket import WebSocketApp

# Live-patching torch.load
native_torch_load = torch.load


def wrapped_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return native_torch_load(*args, **kwargs)


torch.load = wrapped_load

# Constants
SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
# (16000 Hz * 30 ms / 1000) * 2 bytes/sample = 960 bytes
FRAME_SIZE_BYTES = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000) * 2
SILENCE_THRESHOLD_MS = 500
CONFIG_FILE = "config-server.toml"
SYMBOL_REMOVE_LIST = ["*", "…", "(", ")"]


# Config
class AIModel(BaseModel):
    api_base_url: str
    api_key: str
    model_name: str
    system_prompt: str


class Config(BaseModel):
    brain: AIModel
    image_describer: AIModel
    summariser: AIModel
    max_history_items: int
    heart_rate_url: str
    sample_rate: int
    rvc_model_path: str
    rvc_index_path: str


class HeartrateData(BaseModel):
    heart_rate: int = Field(alias="heartRate")


class HeartrateResponse(BaseModel):
    timestamp: int
    data: HeartrateData


def load_config(filename: str) -> Config:
    with open(filename, mode="rb") as f:
        data = tomli.load(f)

        return Config.model_validate(data)


app = FastAPI()
config = load_config(CONFIG_FILE)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

queues = {
    "summary_input": queue.Queue(),
    "audio_input": queue.Queue(),
    "text_output": queue.Queue(),
    "text_condition": threading.Condition(),
    "interrupt_event": threading.Event(),
}

current_summary = {
    "lock": threading.Lock(),
    "version": 0,
    "current": "",
}

scene = {"lock": threading.Lock(), "version": 0, "current": "You are in an empty void."}

heart_rate = {
    "lock": threading.Lock(),
    "value": 0,
}


class OtherUsefulInfo(TypedDict):
    websocket: WebSocket | None
    loop: asyncio.AbstractEventLoop | None
    lock: threading.Lock


other_useful_info: OtherUsefulInfo = {
    "websocket": None,
    "loop": None,
    "lock": threading.Lock(),
}


class HeartRate(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._url = config.heart_rate_url
        self._connect()

    def _connect(self) -> None:
        self._ws = WebSocketApp(
            self._url,
            on_message=self.on_message,
            on_close=self.on_close,
            on_open=self.on_open,
        )

    def on_open(self, _ws: WebSocketApp) -> None:
        print("Connected to Heart Rate provider.")

    def on_message(self, _ws: WebSocketApp, message: str) -> None:
        try:
            data = HeartrateResponse.model_validate_json(message)
            with heart_rate["lock"]:
                heart_rate["value"] = data.data.heart_rate
        except ValidationError as e:
            print(f"Can't validate Heart Rate response: {e}")

    def on_close(self, ws: WebSocketApp, _x, _y) -> None:
        print("Reconnecting to Heart Rate provider after 10 seconds...")
        time.sleep(10)
        self._connect()

    def run(self):
        self._ws.run_forever()


class VoiceSynthesis(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        # self._websocket = websocket
        # self._loop = loop
        self._tts = KPipeline(lang_code="a", device="cuda")
        self._rvc = BaseLoader(only_cpu=False)
        self._rvc.apply_conf(
            tag="the_voices",
            file_model=config.rvc_model_path,
            pitch_algo="rmvpe+",
            file_index=config.rvc_index_path,
            # index_influence=0.4,
            envelope_ratio=0.5,
            # consonant_breath_protection=0.33,
            respiration_median_filtering=3,
        )
        self._rvc.generate_from_cache(
            audio_data=(np.zeros(2048), config.sample_rate), tag="the_voices"
        )

    def run(self):
        while True:
            q = queues["text_output"]

            if q.qsize() == 0:
                with queues["text_condition"]:
                    queues["text_condition"].wait()
                continue

            with other_useful_info["lock"]:
                if other_useful_info["websocket"] is None:
                    return

                if other_useful_info["loop"] is None:
                    return

            ws = other_useful_info["websocket"]
            loop = other_useful_info["loop"]
            text = q.get_nowait()

            for symbol in SYMBOL_REMOVE_LIST:
                text = text.replace(symbol, "")

            try:
                generator = self._tts(text, voice="af_heart", speed=1.2)
                for _, _, audio_chunk in generator:
                    if queues["interrupt_event"].is_set():
                        print("INTERRUPT EVENT CLEAR")
                        queues["interrupt_event"].clear()
                        break

                    if audio_chunk is None or not isinstance(
                        audio_chunk, torch.FloatTensor
                    ):
                        continue

                    audio_as_np = audio_chunk.numpy().astype(np.float32)
                    final_audio_int16, _ = self._rvc.generate_from_cache(
                        audio_data=(audio_as_np, config.sample_rate),
                        tag="the_voices",
                    )
                    final_audio = final_audio_int16 / 32768.0

                    payload = final_audio.astype(np.float32).tobytes()
                    asyncio.run_coroutine_threadsafe(ws.send_bytes(payload), loop)
            except Exception as e:
                print(f"TTS Error: {e}")
                raise e
            pass


class SummaryAgent(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._summariser_client = OpenAI(
            base_url=config.summariser.api_base_url, api_key=config.summariser.api_key
        )

    def run(self):
        while True:
            summary_input: list[ChatCompletionMessageParam] = queues[
                "summary_input"
            ].get()
            with current_summary["lock"]:
                previous_summary = current_summary["current"]

            print("TRYING TO GET SUMMARY")
            conversation_history = ""
            for item in summary_input:
                if "content" in item:
                    role = "Assistant" if item["role"] == "assistant" else "User"
                    content = item["content"]
                    if isinstance(content, str):
                        conversation_history += f"{role}: {content}\n"
                    else:
                        print(
                            "Invalid history item (these are usually parsed by the Brain)"
                        )

            print("CONVERSATION HISTORY", conversation_history)
            response = self._summariser_client.chat.completions.create(
                model=config.summariser.model_name,
                messages=[
                    {"role": "system", "content": config.summariser.system_prompt},
                    {
                        "role": "user",
                        "content": f"**Conversation History**\n{conversation_history}\n\n**Previous Summary**\n{previous_summary}",
                    },
                ],
            )

            print("SUMMARY GOTTEN")
            text = response.choices[0].message.content
            if text is None:
                print("Cannot summarise.")
                continue

            print("SUMMARY TEXT", text)
            with current_summary["lock"]:
                current_summary["current"] = text
                current_summary["version"] += 1


class Brain(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._brain_client = OpenAI(
            base_url=config.brain.api_base_url, api_key=config.brain.api_key
        )
        self.history: list[ChatCompletionMessageParam] = []

        self._template = Template(config.brain.system_prompt)
        with current_summary["lock"]:
            summary = current_summary["current"]
            self._system_template_version: int = current_summary["version"]

        with scene["lock"]:
            self._system_template: str = self._template.render(
                summary=summary, scene=scene["current"]
            )
            self._scene_version: int = scene["version"]

    def run(self):
        while True:
            done = False
            attempt = 0
            audio_data = queues["audio_input"].get()

            while not done:
                if (current_summary["version"] > self._system_template_version) or (
                    scene["version"] > self._scene_version
                ):
                    with current_summary["lock"]:
                        summary = current_summary["current"]
                        self._system_template_version = current_summary["version"]

                    with scene["lock"]:
                        self._system_template = self._template.render(
                            summary=summary, scene=scene["current"]
                        )

                print("Template", self._system_template)

                try:
                    buffer = io.BytesIO()
                    sf.write(
                        buffer, audio_data, SAMPLE_RATE, format="WAV", subtype="PCM_16"
                    )
                    b64_audio = base64.b64encode(buffer.getvalue()).decode("utf-8")
                    warning_message = "" if attempt == 0 else "YOU MUST OUTPUT SOMETHING AFTER Assistant:"

                    stream = self._brain_client.chat.completions.create(
                        model="ultravox",  # this should not matter
                        messages=cast(
                            Iterable[ChatCompletionMessageParam],
                            [{"role": "system", "content": self._system_template}]
                            + self.history
                            + [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"Heart Rate: {heart_rate['value']}\n{warning_message}\nAudio: <|audio|>",
                                        },
                                        {
                                            "type": "input_audio",
                                            "input_audio": {
                                                "data": b64_audio,
                                                "format": "wav",
                                            },
                                        },
                                    ],
                                }
                            ],
                        ),
                        timeout=5,
                        stream=True,
                        max_completion_tokens=8192,
                    )

                    transcription = ""
                    assistant = ""
                    consolidated = ""
                    sentence = ""
                    state: Literal[0] | Literal[1] | Literal[2] = 0

                    # duplicate tokens detector
                    last_n_tokens = []
                    n_threshold = 5

                    for chunk in stream:
                        if chunk.choices[0].delta.content:
                            token = chunk.choices[0].delta.content
                            consolidated += token
                            last_n_tokens.append(token.strip())

                            if len(set(last_n_tokens)) - len(last_n_tokens) > n_threshold:
                                print("Brain is looping, exiting early")
                                done = True
                                break

                            if state == 0 and "User:" in consolidated:
                                state = 1
                                continue

                            if state == 1 and "Assistant:" in consolidated:
                                transcription = transcription[: -len("Assistant:")]
                                state = 2
                                continue

                            if state == 1:
                                transcription += token
                                continue

                            if state == 2:
                                sentence += token
                                assistant += token

                                if any(token.endswith(e) for e in {".", "!", "?", "\n"}):
                                    print("LLM: ", sentence.strip())
                                    queues["text_output"].put(sentence.strip())
                                    with queues["text_condition"]:
                                        queues["text_condition"].notify_all()
                                    sentence = ""

                    transcription = transcription.strip()
                    assistant = assistant.strip()
                    print("Full response: ", consolidated)
                    print("Transcription: ", transcription)
                    print("Assistant: ", assistant)
                    if len(assistant) == 0 or len(transcription) == 0:
                        print("WILL TRY AGAIN")
                        attempt += 1
                        # try again aga
                        continue

                    if len(transcription) > 0 and len(assistant) > 0:
                        self.history.append({"role": "user", "content": transcription})
                        self.history.append({"role": "assistant", "content": assistant})
                        done = True

                        if len(self.history) > config.max_history_items:
                            queues["summary_input"].put(self.history)
                            self.history = []
                except Exception as e:
                    print(f"Brain error: {e}")


brain = Brain()
voicesyn = VoiceSynthesis()
summary = SummaryAgent()
hr = HeartRate()


@app.post("/scene")
async def upload_scene(file: UploadFile) -> str:
    # takes the file, figure out a very good description, and then respond
    if file.content_type is None:
        raise HTTPException(
            status_code=400, detail="The file needs to have a content type"
        )

    if "image/" not in file.content_type:
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")

    image_bytes = await file.read()
    encoded_bytes = base64.b64encode(image_bytes)
    base64_string = encoded_bytes.decode("utf-8")
    image_url = f"data:image/{file.content_type};base64,{base64_string}"
    client = OpenAI(
        base_url=config.image_describer.api_base_url,
        api_key=config.image_describer.api_key,
    )
    response = client.chat.completions.create(
        model=config.image_describer.model_name,
        messages=[
            {"role": "system", "content": config.image_describer.system_prompt},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": image_url}}],
            },
        ],
    )

    data = response.choices[0].message.content
    if data is None:
        print("Response is none, cannot proceed")
        raise HTTPException(
            status_code=500, detail="Internal server error while obtaining response"
        )

    print("SCENE DESCRIBED AS: ", data)
    with scene["lock"]:
        scene["current"] = data
        scene["version"] += 1

    return "OK"


@app.websocket("/ws/audio")
async def endpoint(websocket: WebSocket) -> None:
    if other_useful_info["websocket"] is None:
        await websocket.accept()
    else:
        # only accept a single websocket connection
        return

    with other_useful_info["lock"]:
        other_useful_info["websocket"] = websocket
        other_useful_info["loop"] = asyncio.get_event_loop()

    # Client-side: Silence detection (chunk size = 2048)
    # Server-side: VAD processing (chunk size = 960)
    # We separate them; it'll only realistically be useful to collect them together
    # if both chunk sizes are the same
    vad = webrtcvad.Vad(3)

    raw_buffer = bytearray()  # Hold data until 30ms
    speech_buffer = []  # Accumulates audio while user is speaking
    triggered = False  # Currently in speech phase?
    silence_frames = 0  # Silence frame counter

    silence_limit = int(SILENCE_THRESHOLD_MS / FRAME_DURATION_MS)

    try:
        while True:
            data = await websocket.receive_bytes()
            raw_buffer.extend(data)

            while len(raw_buffer) >= FRAME_SIZE_BYTES:
                frame_bytes = raw_buffer[:FRAME_SIZE_BYTES]
                del raw_buffer[:FRAME_SIZE_BYTES]

                is_speech = vad.is_speech(frame_bytes, SAMPLE_RATE)

                chunk_int16 = np.frombuffer(frame_bytes, dtype=np.int16)
                chunk_float32 = chunk_int16.astype(np.float32) / 32768.0

                if triggered:
                    speech_buffer.append(chunk_float32)
                    if is_speech:
                        silence_frames = 0
                    else:
                        silence_frames += 1

                    if silence_frames > silence_limit:
                        full_audio = np.concatenate(speech_buffer)
                        queues["audio_input"].put(full_audio)
                        queues["interrupt_event"].clear()

                        speech_buffer = []
                        triggered = False
                        silence_frames = 0
                        print("--[SPEECH ENDED]--")
                else:
                    if is_speech:
                        # cancel all tts outputs
                        queues["text_output"] = queue.Queue()
                        queues["interrupt_event"].set()
                        print("INTERRUPT EVENT SET")
                        await websocket.send_bytes(b"giveup")

                        triggered = True
                        speech_buffer.append(chunk_float32)
                        print("--[SPEECH STARTED]--")
    except WebSocketDisconnect:
        print("disconnected, stopping threads")
        with other_useful_info["lock"]:
            other_useful_info["websocket"] = None
            other_useful_info["loop"] = None


if __name__ == "__main__":
    brain.start()
    voicesyn.start()
    summary.start()
    hr.start()
    uvicorn.run(app, port=5123)
