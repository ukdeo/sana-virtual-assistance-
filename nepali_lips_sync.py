import os
import time
import queue
import wave
import pickle
import json
import re
from pathlib import Path
from collections import deque

import numpy as np
import sounddevice as sd
import requests
import whisper
from piper import PiperVoice

from openwakeword.model import Model
from openwakeword.utils import download_models

from pylips.speech import RobotFace
from pylips.face import ExpressionPresets
from pylips.speech.system_tts import IPA2VISEME


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hey_sane.onnx"

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1280

WAKE_THRESHOLD = 0.90
WAKE_COOLDOWN = 2.0

SILENCE_THRESHOLD = 500
SILENCE_DURATION = 0.8
MAX_QUESTION_DURATION = 15
QUESTION_WAIT_TIMEOUT = 8
PRE_ROLL_BLOCKS = 5

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "gemma4:e2b"

ROBOT_NAME = "myrobot"
PYLIPS_SERVER = "http://localhost:8000"

VOICE_PATH = BASE_DIR / "ne_NP-google-medium.onnx"


# =====================================================
# AUDIO QUEUE
# =====================================================

audio_queue = queue.Queue(maxsize=100)


def audio_callback(indata, frames, time_info, status):
    audio = indata.copy().reshape(-1)

    try:
        audio_queue.put_nowait(audio)
    except queue.Full:
        try:
            audio_queue.get_nowait()
            audio_queue.put_nowait(audio)
        except (queue.Empty, queue.Full):
            pass


def clear_audio_queue():
    while True:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


# =====================================================
# LOAD MODELS AND CONNECT PYLIPS
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Wake-word model not found: {MODEL_PATH}")

print("Loading Hey Sana wake-word model...")
download_models()
wake_model = Model(
    wakeword_models=[str(MODEL_PATH)],
    inference_framework="onnx"
)

print("Loading Whisper...")
whisper_model = whisper.load_model("small")

print("Connecting to PyLips...")
face = RobotFace(robot_name=ROBOT_NAME, server_ip=PYLIPS_SERVER)
print(f"Face page: {PYLIPS_SERVER}/face/{ROBOT_NAME}")

print("Loading Piper voice...")
os.makedirs("pylips_phrases", exist_ok=True)
piper_voice = PiperVoice.load(str(VOICE_PATH))


# =====================================================
# SPEECH OUTPUT
# =====================================================

def speak(text):
    print("\nSana:", text)
    tag = f"sana_{time.time_ns()}"
    path = f"pylips_phrases/{tag}.wav"

    try:
        face.express(ExpressionPresets.happy, 1000)

        # Piper creates the voice
        with wave.open(path, "wb") as wav_file:
            piper_voice.synthesize_wav(text, wav_file)

        # PyLips' recognizer creates the lip movements
        out = face.tts.model.recognize(path, timestamp=True, lang_id="eng")
        rows = [line.split() for line in out.splitlines() if line.strip()]
        times = [row[0] for row in rows]
        visemes = [IPA2VISEME.get(row[-1], "IDLE") for row in rows]

        with wave.open(path, "rb") as wav_file:
            length = wav_file.getnframes() / wav_file.getframerate()
        times.append(length + 0.2)
        visemes.append("IDLE")

        with open(f"pylips_phrases/{tag}.pkl", "wb") as f:
            pickle.dump((times, visemes), f)

        face.say_file(tag)
        face.wait()
        print("Speech finished.")
    except Exception as error:
        print("SPEECH ERROR:", repr(error))
    finally:
        for name in (path, f"pylips_phrases/{tag}.pkl"):
            try:
                os.remove(name)
            except OSError:
                pass


# =====================================================
# GREETING
# =====================================================

first_activation = True


def greet_sana():
    global first_activation

    if first_activation:
        first_activation = False
        speak("नमस्ते! म सना हुँ। म तपाईंलाई सहयोग गर्न तयार छु।")
    else:
        speak("हजुर! म तपाईंलाई कसरी सहयोग गर्न सक्छु?")


# =====================================================
# LOCAL LLM
# =====================================================

def answer_question(question):
    start = time.monotonic()
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are Sana, a friendly and intelligent "
                        "robot assistant. Speak naturally. Keep answers "
                        "concise. Avoid markdown, lists and symbols "
                        "because your response will be spoken aloud. "
                        "Answer in one or two short sentences. "
                        "Always reply in Nepali, in Devanagari script."
                    )
                },
                {"role": "user", "content": question}
            ],
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {"num_predict": 200}
        },
        timeout=180,
        stream=True
    )
    response.raise_for_status()

    buffer = ""
    for line in response.iter_lines():
        if not line:
            continue

        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])

        buffer += data.get("message", {}).get("content", "")
        *sentences, buffer = re.split(r"(?<=[।?!.])\s+", buffer)

        for sentence in sentences:
            print(f"Sentence ready after {time.monotonic() - start:.1f} s")
            speak(sentence)

    if buffer.strip():
        speak(buffer.strip())


def warm_up():
    print("Loading the LLM into memory...")
    try:
        requests.post(
            OLLAMA_URL,
            json={"model": LLM_MODEL, "messages": [], "keep_alive": -1},
            timeout=300
        ).raise_for_status()
    except requests.RequestException as error:
        print("Warm-up failed:", error)


# =====================================================
# LISTEN AND TRANSCRIBE
# =====================================================

def listen_to_user():
    print("\nSana is listening...")

    recorded_audio = []
    pre_roll = deque(maxlen=PRE_ROLL_BLOCKS)
    speech_started = False
    silence_start = None
    start_time = time.monotonic()

    while True:
        try:
            audio = audio_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))
        now = time.monotonic()

        if not speech_started:
            pre_roll.append(audio)

            if rms > SILENCE_THRESHOLD:
                speech_started = True
                recorded_audio.extend(pre_roll)
                start_time = now
                print("Speech detected...")
            elif now - start_time > QUESTION_WAIT_TIMEOUT:
                print("No question detected.")
                return None
            continue

        recorded_audio.append(audio)

        if rms >= SILENCE_THRESHOLD:
            silence_start = None
        elif silence_start is None:
            silence_start = now
        elif now - silence_start >= SILENCE_DURATION:
            break

        if now - start_time >= MAX_QUESTION_DURATION:
            break

    return np.concatenate(recorded_audio)


def transcribe_question(audio_data):
    print("\nTranscribing...")
    result = whisper_model.transcribe(
        audio_data.astype(np.float32) / 32768.0,
        fp16=False,
        condition_on_previous_text=False,
        language="ne"
    )
    text = result["text"].strip()
    print("Recognized:", text)
    return text


def process_question():
    try:
        audio_data = listen_to_user()

        if audio_data is None:
            speak("मैले तपाईंको प्रश्न सुनिनँ।")
            return

        question = transcribe_question(audio_data)

        if not question:
            speak("माफ गर्नुहोस्, मैले बुझिनँ।")
            return

        answer_question(question)

    except requests.RequestException as error:
        print("Ollama connection error:", error)
        speak("माफ गर्नुहोस्, मेरो ए आई सेवा अहिले उपलब्ध छैन।")

    except Exception as error:
        print("Processing error:", error)
        speak("माफ गर्नुहोस्, केही गडबड भयो।")


# =====================================================
# WAKE WORD
# =====================================================

def detect_wake_word(audio):
    predictions = wake_model.predict(audio)
    score = max((float(v) for v in predictions.values()), default=0.0)

    if score >= WAKE_THRESHOLD:
        print("\nHey Sana detected! Score:", round(score, 3))
        return True

    return False


def reset_wake_word():
    wake_model.reset()

    for _ in range(30):
        wake_model.predict(np.zeros(BLOCK_SIZE, dtype=np.int16))


# =====================================================
# MAIN LOOP
# =====================================================

def main():
    last_finished = 0.0
    warm_up()

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=audio_callback
        ):
            print("Say: Hey Sana. Press CTRL+C to stop.")

            while True:
                try:
                    audio = audio_queue.get(timeout=1)
                except queue.Empty:
                    continue

                if time.monotonic() - last_finished < WAKE_COOLDOWN:
                    continue

                if detect_wake_word(audio):
                    clear_audio_queue()
                    greet_sana()
                    time.sleep(0.3)
                    clear_audio_queue()
                    process_question()
                    time.sleep(0.4)     # let the room echo fade

                    reset_wake_word()
                    clear_audio_queue()
                    last_finished = time.monotonic()

                    print("\nSana is ready again. Say Hey Sana.")

    except KeyboardInterrupt:
        print("\nSana assistant stopped.")


if __name__ == "__main__":
    main()