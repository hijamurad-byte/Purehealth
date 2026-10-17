"""Generate narration clips for Day 01 with Kokoro TTS (offline)."""
import json, os, sys
import soundfile as sf
from kokoro_onnx import Kokoro

MODEL_DIR = os.environ.get("KOKORO_DIR", "/tmp/claude-0/tts")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
LINES = {
    "intro": ("Day one! Let's introduce ourselves.", "af_heart", 1.05),
    "l1": ("Hello! My name is Sara.", "af_heart", 0.95),
    "l2": ("I am eleven years old.", "af_heart", 0.95),
    "l3": ("Nice to meet you!", "af_heart", 0.95),
    "outro": ("Now it's your turn!", "af_heart", 1.05),
}

os.makedirs(OUT, exist_ok=True)
k = Kokoro(f"{MODEL_DIR}/kokoro-v1.0.int8.onnx", f"{MODEL_DIR}/voices-v1.0.bin")
durs = {}
for key, (text, voice, speed) in LINES.items():
    s, sr = k.create(text, voice=voice, speed=speed, lang="en-us")
    sf.write(f"{OUT}/{key}.wav", s, sr)
    durs[key] = round(len(s) / sr, 3)
json.dump(durs, open(f"{OUT}/durations.json", "w"), indent=1)
print(durs)
