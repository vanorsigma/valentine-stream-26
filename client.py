import queue
import threading
import time

import numpy as np
import sounddevice
import tomli
import torch
import websocket
from noisereduce.torchgate import TorchGate as TG
from pydantic import BaseModel

# Constants
CONFIG_FILE = "config-client.toml"
GATE_THRESHOLD = 0.015
GATE_HOLD_FRAMES = 10


class Config(BaseModel):
    server_ip: str
    server_port: int
    mic_sample_rate: int
    out_sample_rate: int


def load_config(filename: str) -> Config:
    try:
        with open(filename, mode="rb") as f:
            data = tomli.load(f)
            return Config.model_validate(data)
    except tomli.TOMLDecodeError as e:
        print(f"Cannot load config file {e}")
        exit(1)


queues = {
    "playback": queue.Queue(),
    "playback_lock": threading.Lock(),
}
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
config = load_config(CONFIG_FILE)

websocket.setdefaulttimeout(30)


def on_message(_ws: websocket.WebSocketApp, message: bytearray) -> None:
    if message.startswith(b'giveup'):
        with queues["playback_lock"]:
            queues["playback"] = queue.Queue()
        return

    audio_chunk = np.frombuffer(message, dtype=np.float32)
    queues["playback"].put(audio_chunk)


def on_open(ws: websocket.WebSocketApp) -> None:
    print("Connected to the remote server!")

    tg = TG(sr=config.mic_sample_rate, nonstationary=True).to(device)
    data = {
        "buffer": [],
        "buffer_len": 0,
    }

    def stream_mic():
        gate_state = {
            "is_open": False,
            "hold_counter": 0,
        }

        def callback(
            indata: np.ndarray,
            _frames: int,
            _time: int,
            status: sounddevice.CallbackFlags,
        ):
            if status:
                print(status)

            input_tensor = torch.from_numpy(indata).float().to(device=device)
            input_tensor = input_tensor.t()

            data["buffer"].append(input_tensor)
            data["buffer_len"] += input_tensor.shape[1]

            if data["buffer_len"] < 2048:
                return

            exported_tensor = torch.concatenate(data["buffer"], dim=1)
            data["buffer"] = []
            data["buffer_len"] = 0

            if exported_tensor is not None:
                rms = torch.sqrt(torch.mean(exported_tensor ** 2)).item()

                if rms > GATE_THRESHOLD:
                    # loud
                    gate_state["is_open"] = True
                    gate_state["hold_counter"] = GATE_HOLD_FRAMES
                elif gate_state["hold_counter"] > 0:
                    # quiet
                    gate_state["hold_counter"] -= 1
                    gate_state["is_open"] = True
                else:
                    # timer expired, close gate
                    gate_state["is_open"] = False

                if not gate_state["is_open"]:
                    return

                with torch.no_grad():
                    speech = tg(exported_tensor)

                as_float32 = speech.cpu().numpy()
                as_int16 = (as_float32 * 32768.0).astype(np.int16)
                raw_bytes = as_int16.tobytes()
                ws.send(raw_bytes, opcode=websocket.ABNF.OPCODE_BINARY)

                # clear output queue
                # with queues["playback_lock"]:
                #     queues["playback"] = queue.Queue()

        with sounddevice.InputStream(
            samplerate=config.mic_sample_rate,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while ws.sock and ws.sock.connected:
                sounddevice.sleep(100)

    def stream_playback():
        state = {"current_chunk": None, "offset": 0}

        def callback(
            outdata: np.ndarray,
            frames: int,
            _time: int,
            status: sounddevice.CallbackFlags,
        ):
            if status:
                print(status)

            samples_written = 0

            while samples_written < frames:
                if state["current_chunk"] is None:
                    try:
                        chunk = queues["playback"].get_nowait()
                        state["current_chunk"] = chunk
                        state["offset"] = 0
                    except queue.Empty:
                        outdata[samples_written:] = 0
                        return

                # copy a suitable sized chunk to the output
                chunk = state["current_chunk"]
                chunk_len = len(chunk)
                current_offset = state["offset"]

                to_copy = min(chunk_len - current_offset, frames - samples_written)

                outdata[samples_written : samples_written + to_copy] = chunk[
                    current_offset : current_offset + to_copy
                ].reshape(-1, 1)

                samples_written += to_copy
                state["offset"] += to_copy

                # done with current chunk
                if state["offset"] >= chunk_len:
                    state["current_chunk"] = None
                    state["offset"] = 0

        with sounddevice.OutputStream(
            samplerate=config.out_sample_rate,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while ws.sock and ws.sock.connected:
                sounddevice.sleep(100)

    threading.Thread(target=stream_mic, daemon=True).start()
    threading.Thread(target=stream_playback, daemon=True).start()


if __name__ == "__main__":
    while True:
        try:
            ws = websocket.WebSocketApp(
                f"ws://{config.server_ip}:{config.server_port}/ws/audio",
                on_message=on_message,
                on_open=on_open,
            )
            ws.run_forever()

            print("Disconnected! Retrying after 5s...")
            time.sleep(5)
        except KeyboardInterrupt:
            print("User interrupted, qutting")
            exit(0)
