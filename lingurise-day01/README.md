# LinguRise – English for Grade 6 · Day 01: Introduce Yourself

A 15-second vertical (1080×1920, 30 fps) English lesson clip for 6th grade. It is the first in a sequenced daily series that follows the Israeli English curriculum (Foundation level, social interaction domain).

| Time | Scene |
|---|---|
| 0.0–2.4 s | LinguRise logo reveal (impact, flash, shine) + "DAY 1 – Introduce Yourself / كيف أعرّف عن نفسي؟" |
| 2.4–5.3 s | Phrase 1: **Hello! My name is Sara.** (word-by-word pop, highlighter, Arabic translation) |
| 5.3–8.0 s | Phrase 2: **I am 11 years old.** |
| 8.0–10.4 s | Phrase 3: **Nice to meet you!** + confetti |
| 10.4–13.4 s | Your turn: *My name is ____. I am ___ years old.* |
| 13.4–15.0 s | End card: Tomorrow – Day 2: Numbers 1–20 |

## Build

```bash
pip install kokoro-onnx soundfile scipy pillow numpy rembg[cpu]
# Kokoro model files (kokoro-v1.0.int8.onnx, voices-v1.0.bin) from
# https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
KOKORO_DIR=/path/to/models python3 voice.py   # narration
python3 render.py                              # -> out/LinguRise_Day01_Introduce_Yourself.mp4
python3 render.py --photo teacher.jpg          # use a real photo; the background is removed automatically (rembg)
```
