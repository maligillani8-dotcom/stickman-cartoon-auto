#!/usr/bin/env python3
"""
Stickman cartoon Shorts generator (9:16)

Pipeline:  LLM story -> AI images -> TTS voice -> ffmpeg video -> (optional) YouTube upload

Local test without any API keys:   MOCK=1 python main.py
"""
import asyncio
import json
import os
import pathlib
import random
import re
import subprocess
import time
import urllib.parse
from datetime import datetime, timezone

import requests
from PIL import Image, ImageDraw, ImageFont

import rig

ROOT = pathlib.Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "output"
HISTORY = ROOT / "history.json"
MUSIC_DIR = ROOT / "music"  # optional: put any .mp3 here for background music

W, H, FPS = 1080, 1920, 30
MOCK = os.getenv("MOCK") == "1"
NARRATION = os.getenv("NARRATION", "1") == "1"
VOICE = os.getenv("TTS_VOICE", "en-US-GuyNeural")
# MOTION: "rig"   = stickmen drawn by code, real movement (free, recommended)
#         "ai"    = AI image-to-video clips from Pollinations (credits needed, falls back to still)
#         "still" = AI still image + zoom (old behaviour)
MOTION = os.getenv("MOTION", "rig").strip().lower()
N_SCENES = int(os.getenv("N_SCENES") or (4 if MOTION == "ai" else 6))
CAPTIONS = (os.getenv("CAPTIONS") or ("0" if MOTION == "ai" else "1")) == "1"
# --- settings for MOTION=ai (cinematic AI video with its own voice, like Veo clips)
AI_VIDEO_MODEL = os.getenv("POLLINATIONS_VIDEO_MODEL", "veo")
AI_IMAGE_MODEL = os.getenv("AI_IMAGE_MODEL", "gptimage")
AI_CLIP_SECONDS = int(os.getenv("AI_CLIP_SECONDS") or 6)
AI_I2V = os.getenv("AI_I2V", "1") == "1"            # first make a still, then animate it
DIALOGUE_LANG = os.getenv("DIALOGUE_LANG", "Urdu")  # language spoken by the characters

COLORS = ["Golden", "Red", "Blue", "Green", "Orange", "Pink", "Purple", "Yellow"]

STYLE = (
    "funny 2D cartoon illustration, vertical 9:16 composition, bold clean outlines, "
    "bright saturated colors, detailed colorful background, expressive faces, "
    "no text, no letters, no watermark"
)


CAST = {
    "golden": ("Golden Stickman: a poor, kind stickman with a very large round white head, big expressive cartoon eyes, "
               "round glasses, a ragged yellow patched shirt, torn yellow trousers and worn brown shoes"),
    "black": ("Black Stickman: a rich, arrogant stickman with a very large round white head, big expressive cartoon eyes, "
              "a black designer outfit, a gold chain necklace and cream sneakers"),
}
CAST_TEXT = CAST["golden"] + ". " + CAST["black"] + "."
STYLE_CINE = ("2D cartoon stickman characters with thick clean black outlines and flat cel shading, standing in a "
              "realistic photographic background with shallow depth of field and cinematic lighting, vertical 9:16, "
              "no text, no subtitles")


def characters(color: str) -> str:
    c = color.lower()
    return (
        f"{color} Stickman: a stickman with a big round white head, simple black eyes, "
        f"thin black arms and legs, wearing a {c} t-shirt and {c} sneakers. "
        "Black Stickman: a stickman with a big round white head, simple black eyes, "
        "entirely black body and black clothes, black and white sneakers."
    )


# ----------------------------------------------------------------- helpers
def check(r: requests.Response):
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd[:3]))}...\n{p.stderr[-1500:]}")
    return p.stdout


def audio_len(path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)])
    return float(out.strip())


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    s, e = text.find("{"), text.rfind("}")
    return json.loads(text[s:e + 1])


# ----------------------------------------------------------------- history
def load_history() -> list:
    try:
        data = json.loads(HISTORY.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def past_titles(hist: list) -> list:
    out = []
    for x in hist[-25:]:
        out.append(x.get("title") if isinstance(x, dict) else str(x))
    return [t for t in out if t]


def pick_color(hist: list) -> str:
    if MOTION == "ai":
        return "Golden"
    last = hist[-1].get("rival") if hist and isinstance(hist[-1], dict) else None
    return random.choice([c for c in COLORS if c != last])


# ----------------------------------------------------------------- LLM (story)
def build_story_prompt(color: str, past: list) -> str:
    return f"""You write funny, family-friendly stickman cartoon YouTube Shorts (slapstick, clever twists).
Characters: "{color} Stickman" and "Black Stickman" - playful rivals who prank or outsmart each other.
Write ONE new story with exactly {N_SCENES} scenes: setup -> escalation -> funny twist/payoff.
Ideas already used (do NOT repeat): {past}

Rules:
- "image_prompt": English, 1-2 sentences. Describe ONLY the place, the action and the facial expressions.
  Always name who is in the shot using "{color} Stickman" / "Black Stickman". Do NOT describe how the characters look.
- "caption": max 7 words, punchy on-screen text.
- "narration": one short playful sentence read aloud, max 14 words.
- No violence, weapons or blood. Cartoon slapstick only.

Return ONLY valid JSON, nothing else:
{{"title": "short funny hook", "description": "1-2 sentences", "scenes": [{{"image_prompt": "...", "caption": "...", "narration": "..."}}]}}"""


def _openai_compat(url, key, model, prompt):
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "temperature": 1.0,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=120,
    )
    check(r)
    return r.json()["choices"][0]["message"]["content"]


def _ver(name: str) -> float:
    mt = re.search(r"(\d+(?:\.\d+)?)", name)
    return float(mt.group(1)) if mt else 0.0


def gemini_models() -> list:
    """Ask Google which models exist right now (names change often)."""
    if os.getenv("GEMINI_MODEL"):
        return [os.environ["GEMINI_MODEL"]]
    found = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                         params={"pageSize": 200}, timeout=60)
        check(r)
        bad = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "native", "exp", "vision")
        for mo in r.json().get("models", []):
            n = mo["name"].split("/")[-1]
            if "generateContent" in mo.get("supportedGenerationMethods", []) and "flash" in n \
                    and not any(x in n for x in bad):
                found.append(n)
        found.sort(key=lambda n: (-_ver(n), "lite" in n))
    except Exception as e:
        print(f"[story] could not list Gemini models: {e}")
    return list(dict.fromkeys(found[:4] + ["gemini-3.5-flash-lite", "gemini-3.5-flash"]))


def groq_models() -> list:
    if os.getenv("GROQ_MODEL"):
        return [os.environ["GROQ_MODEL"]]
    found = []
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=60)
        check(r)
        bad = ("whisper", "guard", "tts", "orpheus", "playai", "distil", "safeguard", "embed")
        ids = [x["id"] for x in r.json().get("data", []) if not any(b in x["id"].lower() for b in bad)]
        good = ("versatile", "70b", "120b", "maverick", "gpt-oss", "kimi", "qwen")
        found = sorted(ids, key=lambda i: -sum(g in i.lower() for g in good))
    except Exception as e:
        print(f"[story] could not list Groq models: {e}")
    return found[:4]


def call_gemini(model, prompt):
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}],
              "generationConfig": {"responseMimeType": "application/json", "temperature": 1.0}},
        timeout=120,
    )
    check(r)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def call_groq(model, prompt):
    return _openai_compat("https://api.groq.com/openai/v1/chat/completions",
                          os.environ["GROQ_API_KEY"], model, prompt)


def call_pollinations_text(model, prompt):
    return _openai_compat("https://gen.pollinations.ai/v1/chat/completions",
                          os.environ["POLLINATIONS_API_KEY"], model, prompt)


def validate_story(d: dict) -> dict:
    scenes = [s for s in d.get("scenes", []) if str(s.get("image_prompt", "")).strip()]
    if len(scenes) < 3:
        raise ValueError("story has too few scenes")
    for s in scenes:
        s["caption"] = str(s.get("caption", "")).strip()
        s["narration"] = str(s.get("narration") or s["caption"]).strip()
    d["scenes"] = scenes[:N_SCENES]
    d["title"] = str(d.get("title", "Stickman Fun")).strip()
    d["description"] = str(d.get("description", "")).strip()
    return d


def generate_story(color: str, past: list) -> dict:
    if MOTION == "ai":
        prompt = build_ai_prompt(past)
        validate = validate_ai
    elif MOTION == "rig":
        prompt = build_rig_prompt(color, past)
        validate = lambda d: validate_rig(d, color)
    else:
        prompt = build_story_prompt(color, past)
        validate = validate_story
    providers = [("gemini", call_gemini, gemini_models, "GEMINI_API_KEY"),
                 ("groq", call_groq, groq_models, "GROQ_API_KEY"),
                 ("pollinations", call_pollinations_text, lambda: ["openai", "mistral"], "POLLINATIONS_API_KEY")]
    for name, fn, models, env in providers:
        if not os.getenv(env):
            continue
        for model in models():
            try:
                story = validate(extract_json(fn(model, prompt)))
                print(f"[story] ok via {name}/{model}: {story['title']}")
                return story
            except Exception as e:
                print(f"[story] {name}/{model} failed: {str(e)[:200]}")
    raise RuntimeError("No LLM provider worked (check API key secrets / quota).")


def mock_story(color: str) -> dict:
    caps = ["Sunny desert day", "Black takes a nap", f"{color} digs a trap", "Surprise!", "Oops...", "Karma wins"]
    return {"title": "Desert Prank", "description": "Mock test video.",
            "scenes": [{"image_prompt": c, "caption": c, "narration": c} for c in caps[:N_SCENES]]}


# ----------------------------------------------------------------- images
def fit_cover(img: Image.Image, w: int, h: int) -> Image.Image:
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def gen_pollinations(prompt: str, seed: int, model: str = None) -> bytes:
    key = os.getenv("POLLINATIONS_API_KEY")
    r = requests.get(
        "https://gen.pollinations.ai/image/" + urllib.parse.quote(prompt, safe=""),
        params={"model": model or os.getenv("POLLINATIONS_MODEL", "flux"),
                "width": 720, "height": 1280, "seed": seed, "nologo": "true"},
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=240,
    )
    check(r)
    if "image" not in r.headers.get("content-type", ""):
        raise RuntimeError("Pollinations did not return an image")
    return r.content


def gen_hf(prompt: str) -> bytes:
    r = requests.post(
        "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
        headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
        json={"inputs": prompt},
        timeout=240,
    )
    check(r)
    return r.content


def mock_image(idx: int) -> Image.Image:
    img = Image.new("RGB", (720, 1280), (135, 206, 235))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 820, 720, 1280), fill=(237, 201, 120))

    def man(cx, shirt):
        d.ellipse((cx - 70, 500, cx + 70, 640), fill="white", outline="black", width=6)
        d.ellipse((cx - 30, 555, cx - 18, 567), fill="black")
        d.ellipse((cx + 18, 555, cx + 30, 567), fill="black")
        d.rectangle((cx - 45, 650, cx + 45, 770), fill=shirt)
        for dx in (-25, 25):
            d.line((cx + dx, 770, cx + dx * 1.6, 880), fill="black", width=14)
        d.line((cx - 45, 670, cx - 110, 740), fill="black", width=14)
        d.line((cx + 45, 670, cx + 110, 740), fill="black", width=14)

    man(220 + idx * 20, (255, 200, 0))
    man(500 - idx * 20, "black")
    return img


def fetch_image(full_prompt: str, idx: int) -> Image.Image:
    raw, last_err = None, None
    for attempt in range(3):
        try:
            raw = gen_pollinations(full_prompt, random.randint(1, 10**6))
            break
        except Exception as e:
            last_err = e
            print(f"[image {idx}] pollinations attempt {attempt + 1} failed: {e}")
            time.sleep(6 * (attempt + 1))
    if raw is None and os.getenv("HF_TOKEN"):
        try:
            raw = gen_hf(full_prompt)
        except Exception as e:
            last_err = e
            print(f"[image {idx}] HF fallback failed: {e}")
    if raw is None:
        raise RuntimeError(f"image {idx} failed: {last_err}")
    tmp = WORK / f"raw{idx:02d}.bin"
    tmp.write_bytes(raw)
    return Image.open(tmp).convert("RGB")


def make_image(prompt: str, color: str, idx: int, cine: bool = False) -> pathlib.Path:
    path = WORK / f"scene{idx:02d}.png"
    if MOCK:
        img = mock_image(idx)
    else:
        full = (f"{prompt.strip()} {CAST_TEXT} {STYLE_CINE}" if cine
                else f"{prompt.strip()} {characters(color)} {STYLE}")
        img = fetch_image(full, idx)
    fit_cover(img, 1620, 2880).save(path)  # 1.5x for smooth zoom
    time.sleep(2)
    return path


BG_STYLE = ("funny 2D cartoon illustration, vertical 9:16 composition, bold clean outlines, "
            "bright saturated colors, detailed colorful background, no text, no letters, no watermark")


def make_background(prompt: str, idx: int, ground: float) -> Image.Image:
    """Empty AI background (no characters) as RGBA, size of the rig frame."""
    if MOCK:
        img = Image.new("RGB", (rig.FW, rig.FH), (135, 206, 235))
        ImageDraw.Draw(img).rectangle((0, int(ground * rig.FH), rig.FW, rig.FH), fill=(237, 201, 120))
    else:
        full = (f"{prompt.strip()}. Empty scene, no characters, no people, no animals, "
                f"wide flat open ground across the lower part of the picture. {BG_STYLE}")
        img = fit_cover(fetch_image(full, idx), rig.FW, rig.FH)
        time.sleep(2)
    return img.convert("RGBA")


# ----------------------------------------------------------------- captions
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "DejaVuSans-Bold.ttf"]


def load_font(size: int):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def caption_png(text: str, idx: int) -> pathlib.Path:
    path = WORK / f"cap{idx:02d}.png"
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if text:
        d = ImageDraw.Draw(img)
        font = load_font(88)
        lines, cur = [], ""
        for word in text.upper().split():
            test = f"{cur} {word}".strip()
            if d.textlength(test, font=font) <= W - 160:
                cur = test
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
        y = 260  # top area: keeps captions off the characters
        for line in lines:
            d.text((W / 2, y), line, font=font, fill=(255, 235, 59), anchor="ma",
                   stroke_width=10, stroke_fill="black")
            y += 110
    img.save(path)
    return path


# ----------------------------------------------------------------- voice
async def _tts(text: str, path: pathlib.Path):
    import edge_tts
    await edge_tts.Communicate(text, VOICE, rate="+8%").save(str(path))


def make_voice(text: str, idx: int):
    if MOCK or not NARRATION or not text:
        return None
    path = WORK / f"voice{idx:02d}.mp3"
    try:
        asyncio.run(_tts(text, path))
        if path.exists() and path.stat().st_size > 1000:
            return path
    except Exception as e:
        print(f"[voice {idx}] TTS failed, using silence: {e}")
    return None


# ----------------------------------------------------------------- video
def render_segment(img, cap, voice, dur, out):
    frames = int(dur * FPS)
    z = (f"1+0.15*on/{frames}" if random.random() < 0.5 else f"1.15-0.15*on/{frames}")
    fc = (f"[0:v]zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
          f":d={frames}:s={W}x{H}:fps={FPS},format=yuv420p[bg];"
          "[bg][1:v]overlay=0:0:format=auto,format=yuv420p[v];"
          "[2:a]aresample=44100,aformat=channel_layouts=stereo,apad[a]")
    cmd = ["ffmpeg", "-y", "-i", str(img), "-i", str(cap)]
    cmd += ["-i", str(voice)] if voice else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.2f}",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", str(out)]
    run(cmd)


def join_segments(segs, final: pathlib.Path):
    lst = WORK / "list.txt"
    lst.write_text("".join(f"file '{s.resolve()}'\n" for s in segs))
    joined = WORK / "joined.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined)])
    music = sorted(MUSIC_DIR.glob("*.mp3")) if MUSIC_DIR.exists() else []
    if music:
        run(["ffmpeg", "-y", "-i", str(joined), "-stream_loop", "-1", "-i", str(random.choice(music)),
             "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:weights='1 0.12':dropout_transition=0[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest", str(final)])
    else:
        joined.replace(final)


# ----------------------------------------------------------------- MODE rig (code-drawn, real movement)
def build_rig_prompt(color: str, past: list) -> str:
    acts = ", ".join(rig.ACTIONS)
    moods = ", ".join(rig.MOODS)
    return f"""You direct funny, family-friendly stickman cartoon YouTube Shorts. The stickmen are drawn and animated by a program, you only direct them.
Characters: "color" = {color} Stickman, "black" = Black Stickman. Playful rivals who prank or outsmart each other.
Write ONE new story with exactly {N_SCENES} scenes: setup -> escalation -> funny twist/payoff.
Ideas already used (do NOT repeat): {past}

Every scene has:
- "background": English description of an EMPTY place (no people, no characters), e.g. "sunny desert with a wooden hut, flat sandy ground".
- "ground": 0.72-0.88 = where the floor is in the picture (0 = top, 1 = bottom). Use 0.82 unless the background is different.
- "caption": max 7 words, punchy on-screen text.
- "narration": one short playful sentence read aloud, max 14 words.
- "actors": 1 or 2 actors, each: {{"who": "color" or "black", "action": one of [{acts}], "from_x": 0.15-0.85, "to_x": 0.15-0.85, "facing": "left" or "right", "mood": one of [{moods}]}}
Rules for actors:
- from_x / to_x = horizontal position (0 = left edge, 1 = right edge). Only walk/run/sneak move from from_x to to_x; every other action stays at from_x.
- Two actors in one scene must be at least 0.3 apart and should face each other unless one sneaks up.
- "sit" = sits on a chair that is drawn automatically (drinks a juice), "dig" = digs with a shovel, "fall" = falls on the back, "laugh" = laughs, "surprised" = jumps back in shock.
- No violence, weapons or blood. Cartoon slapstick only.

Return ONLY valid JSON, nothing else:
{{"title": "short funny hook", "description": "1-2 sentences", "scenes": [{{"background": "...", "ground": 0.82, "caption": "...", "narration": "...", "actors": [{{"who": "color", "action": "walk", "from_x": 0.2, "to_x": 0.5, "facing": "right", "mood": "happy"}}]}}]}}"""


def validate_rig(d: dict, color: str) -> dict:
    scenes = []
    for s in d.get("scenes", []):
        acts = []
        for a in list(s.get("actors", []))[:2]:
            who = "black" if str(a.get("who", "")).lower().startswith("black") else "color"
            action = a.get("action", "idle")
            action = action if action in rig.ACTIONS else "idle"
            default_x = 0.3 if not acts else 0.7
            x0 = min(0.85, max(0.15, float(a.get("from_x", default_x))))
            x1 = min(0.85, max(0.15, float(a.get("to_x", x0))))
            if action not in rig.LOCOMOTION:
                x1 = x0
            facing = 1 if str(a.get("facing", "right")).lower() == "right" else -1
            if action in rig.LOCOMOTION and abs(x1 - x0) > 0.03:
                facing = 1 if x1 > x0 else -1
            mood = a.get("mood") if a.get("mood") in rig.MOODS else None
            acts.append({"spec": rig.make_spec(who, color), "action": action,
                         "x0": x0, "x1": x1, "facing": facing, "mood": mood})
        if len(acts) == 2 and not any(a["action"] in rig.LOCOMOTION for a in acts):
            left, right = sorted(acts, key=lambda a: a["x0"])
            left["facing"], right["facing"] = 1, -1
        for a in acts:  # a fall goes backwards: keep the lying body inside the frame
            if a["action"] == "fall":
                a["x0"] = a["x1"] = max(a["x0"], 0.62) if a["facing"] == 1 else min(a["x0"], 0.38)
        bg = str(s.get("background", "")).strip()
        if not acts or not bg:
            continue
        caption = str(s.get("caption", "")).strip()
        scenes.append({"background": bg,
                       "ground": min(0.9, max(0.7, float(s.get("ground", 0.82)))),
                       "caption": caption,
                       "narration": str(s.get("narration") or caption).strip(),
                       "actors": acts})
    if len(scenes) < 3:
        raise ValueError("story has too few usable scenes")
    return {"title": str(d.get("title", "Stickman Fun")).strip(),
            "description": str(d.get("description", "")).strip(),
            "scenes": scenes[:N_SCENES]}


def mock_rig_story(color: str) -> dict:
    A = lambda who, action, x0, x1=None, facing="right", mood=None: {
        "who": who, "action": action, "from_x": x0, "to_x": x1 if x1 is not None else x0,
        "facing": facing, "mood": mood}
    raw = {"title": "Desert Prank", "description": "Mock test video.", "scenes": [
        {"background": "desert", "caption": "Black chills in the sun", "narration": "x",
         "actors": [A("black", "sit", 0.7, facing="left"), A("color", "walk", 0.1, 0.4)]},
        {"background": "desert", "caption": f"{color} digs a trap", "narration": "x",
         "actors": [A("color", "dig", 0.3), A("black", "sit", 0.72, facing="left")]},
        {"background": "desert", "caption": "Sneaky...", "narration": "x",
         "actors": [A("color", "sneak", 0.15, 0.55), A("black", "wave", 0.75, facing="left")]},
        {"background": "desert", "caption": "Black laughs", "narration": "x",
         "actors": [A("black", "laugh", 0.7, facing="left"), A("color", "angry", 0.3)]},
        {"background": "desert", "caption": "Oops!", "narration": "x",
         "actors": [A("color", "fall", 0.65), A("black", "surprised", 0.25)]},
        {"background": "desert", "caption": "Karma wins", "narration": "x",
         "actors": [A("black", "jump", 0.3), A("color", "cry", 0.7, facing="left")]},
    ]}
    return validate_rig(raw, color)


def render_rig_segment(bg, actors, ground, cap, voice, dur, out):
    fc = (f"[0:v]scale={W}:{H}:flags=lanczos,format=yuv420p[bg];"
          "[bg][1:v]overlay=0:0:format=auto,format=yuv420p[v];"
          "[2:a]aresample=44100,aformat=channel_layouts=stereo,apad[a]")
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{rig.FW}x{rig.FH}",
           "-r", str(FPS), "-i", "pipe:0", "-i", str(cap)]
    cmd += ["-i", str(voice)] if voice else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.2f}",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", str(out)]
    log_path = WORK / "ffmpeg_rig.log"
    with open(log_path, "wb") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log)
        try:
            rig.render_scene(bg, actors, ground, dur, FPS, p.stdin.write)
            p.stdin.close()
        except BrokenPipeError:
            pass
        rc = p.wait()
    if rc != 0:
        raise RuntimeError("ffmpeg (rig) failed:\n" + log_path.read_text(errors="ignore")[-1500:])


# ----------------------------------------------------------------- MODE ai (cinematic AI video + dialogue)
def build_ai_prompt(past: list) -> str:
    return f"""You write short, funny and emotional stickman cartoon YouTube Shorts (rich vs poor, karma, kindness, clever comebacks).
Cast (fixed): "golden" = Golden Stickman, poor, kind, wears glasses and a ragged yellow shirt.
              "black"  = Black Stickman, rich, a bit arrogant, black designer outfit and a gold chain.
Write ONE new story with exactly {N_SCENES} scenes. Each scene is ONE continuous shot of about {AI_CLIP_SECONDS} seconds with short spoken dialogue (2-3 short lines in total).
Ideas already used (do NOT repeat): {past}

Each scene has:
- "setting": a real-world photographic place (e.g. luxury shopping street with a golden Rolls-Royce, tea stall, bus stop, school gate)
- "shot": camera framing, e.g. "close-up of both faces" or "wide shot, both characters full body"
- "action": what happens visually, 1-2 sentences (positions, gestures, facial expressions)
- "dialogue": list of {{"who": "golden" or "black", "line": "..."}}  spoken in {DIALOGUE_LANG}, max 10 words per line
No violence, weapons, abuse or hate. The ending must carry a positive moral.

Return ONLY valid JSON, nothing else:
{{"title": "short hook", "description": "1-2 sentences", "scenes": [{{"setting": "...", "shot": "...", "action": "...", "dialogue": [{{"who": "black", "line": "..."}}]}}]}}"""


def validate_ai(d: dict) -> dict:
    scenes = []
    for s in d.get("scenes", []):
        setting, action = str(s.get("setting", "")).strip(), str(s.get("action", "")).strip()
        shot = str(s.get("shot", "medium shot")).strip()
        lines, spoken = [], []
        for x in list(s.get("dialogue", []))[:4]:
            who = "Black Stickman" if str(x.get("who", "")).lower().startswith("black") else "Golden Stickman"
            line = str(x.get("line", "")).strip()
            if line:
                lines.append(f'{who} says: "{line}"')
                spoken.append(line)
        if not setting or not action:
            continue
        scenes.append({
            "image_prompt": f"{shot}. {setting}. {action}",
            "video_prompt": (f"{shot}. {setting}. {action}. Dialogue spoken aloud in {DIALOGUE_LANG} "
                             f"with lip-sync: {' '.join(lines)}"),
            "caption": "", "narration": " ".join(spoken)})
    if len(scenes) < 2:
        raise ValueError("story has too few usable scenes")
    return {"title": str(d.get("title", "Golden vs Black Stickman")).strip(),
            "description": str(d.get("description", "")).strip(), "scenes": scenes[:N_SCENES]}


def has_audio(path) -> bool:
    out = run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
               "stream=codec_type", "-of", "csv=p=0", str(path)])
    return "audio" in out


def gen_ai_clip(sc: dict, idx: int):
    """still -> (optional) image-to-video with sound; falls back to text-to-video. Returns mp4 path or None."""
    key = os.getenv("POLLINATIONS_API_KEY")
    seed = random.randint(1, 10**6)
    still_prompt = f"{sc['image_prompt']}. {CAST_TEXT} {STYLE_CINE}"
    vid_prompt = (f"{sc['video_prompt']}. {CAST_TEXT} {STYLE_CINE}. "
                  "Smooth natural animation, the characters talk with lip-sync, slow camera.")[:1500]
    attempts = []
    if AI_I2V:
        try:
            raw = gen_pollinations(still_prompt, seed, AI_IMAGE_MODEL)
            (WORK / f"still{idx:02d}.png").write_bytes(raw)
            q = {"model": AI_IMAGE_MODEL, "width": 720, "height": 1280, "seed": seed, "nologo": "true"}
            if key and key.startswith("pk_"):
                q["key"] = key
            attempts.append(("i2v", "https://gen.pollinations.ai/image/" + urllib.parse.quote(still_prompt, safe="")
                             + "?" + urllib.parse.urlencode(q)))
        except Exception as e:
            print(f"[clip {idx}] still for image-to-video failed ({e}); trying text-to-video")
    attempts.append(("t2v", None))
    path = WORK / f"clip{idx:02d}.mp4"
    for mode, img_url in attempts:
        params = {"model": AI_VIDEO_MODEL, "duration": AI_CLIP_SECONDS, "aspectRatio": "9:16", "audio": "true"}
        if img_url:
            params["image"] = img_url
        try:
            r = requests.get("https://gen.pollinations.ai/video/" + urllib.parse.quote(vid_prompt, safe=""),
                             params=params, headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=900)
            check(r)
            if "video" not in r.headers.get("content-type", "") and b"ftyp" not in r.content[:32]:
                raise RuntimeError("response is not a video")
            path.write_bytes(r.content)
            print(f"[clip {idx}] ok via {mode} ({AI_VIDEO_MODEL}), audio={has_audio(path)}")
            return path
        except Exception as e:
            print(f"[clip {idx}] {mode} failed: {str(e)[:250]}")
            time.sleep(8)
    return None


def render_video_segment(clip, cap, voice, dur, clip_len, out, own_audio=False):
    pad = max(0.0, dur - clip_len)
    audio_src = "[0:a]" if own_audio else "[2:a]"
    fc = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},"
          f"tpad=stop_mode=clone:stop_duration={pad:.2f},format=yuv420p[bg];"
          "[bg][1:v]overlay=0:0:format=auto,format=yuv420p[v];"
          f"{audio_src}aresample=44100,aformat=channel_layouts=stereo,apad[a]")
    cmd = ["ffmpeg", "-y", "-i", str(clip), "-i", str(cap)]
    if not own_audio:
        cmd += ["-i", str(voice)] if voice else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.2f}",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", str(out)]
    run(cmd)


# ----------------------------------------------------------------- upload
def maybe_upload(video: pathlib.Path, meta: dict):
    need = ["YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"]
    if not all(os.getenv(k) for k in need):
        print("[upload] skipped (YouTube secrets not set) - video is saved in output/")
        return
    from youtube_upload import upload
    vid = upload(video, meta["title"], meta["description"], meta["tags"],
                 os.getenv("YOUTUBE_PRIVACY", "private"))
    print(f"[upload] done: https://youtube.com/shorts/{vid}")


# ----------------------------------------------------------------- main
def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    hist = load_history()
    color = pick_color(hist)
    print(f"[start] {color} Stickman vs Black Stickman  (mock={MOCK})")

    if MOCK:
        story = mock_rig_story(color) if MOTION == "rig" else mock_story(color)
    else:
        story = generate_story(color, past_titles(hist))

    segs = []
    for i, sc in enumerate(story["scenes"], 1):
        print(f"[scene {i}/{len(story['scenes'])}] ({MOTION}) {sc['caption'] or sc['narration'][:50]}")
        cap = caption_png(sc["caption"] if CAPTIONS else "", i)
        seg = WORK / f"seg{i:02d}.mp4"

        if MOTION == "rig":
            voice = make_voice(sc["narration"], i)
            vlen = audio_len(voice) + 0.5 if voice else 0.0
            bg = make_background(sc["background"], i, sc["ground"])
            render_rig_segment(bg, sc["actors"], sc["ground"], cap, voice, max(4.0, vlen), seg)
        elif MOTION == "ai":
            clip = None if MOCK else gen_ai_clip(sc, i)
            clen = audio_len(clip) if clip else 0.0
            own_audio = bool(clip) and has_audio(clip)
            voice = None if own_audio else make_voice(sc["narration"], i)
            vlen = audio_len(voice) + 0.5 if voice else 0.0
            if clip:
                render_video_segment(clip, cap, voice, max(clen, vlen), clen, seg, own_audio)
            else:
                print(f"[scene {i}] AI clip unavailable -> still image fallback")
                img = make_image(sc["image_prompt"], color, i, cine=True)
                render_segment(img, cap, voice, max(3.5, vlen), seg)
        else:
            voice = make_voice(sc["narration"], i)
            vlen = audio_len(voice) + 0.5 if voice else 0.0
            img = make_image(sc["image_prompt"], color, i)
            render_segment(img, cap, voice, max(3.5, vlen), seg)
        segs.append(seg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    final = OUT / f"stickman_{stamp}.mp4"
    join_segments(segs, final)

    title = f"{story['title']} | {color} vs Black Stickman"[:95]
    tags = ["shorts", "animation", "funny", "stickman", "cartoon", "comedy"]
    meta = {"title": title,
            "description": f"{story['description']}\n\n#shorts #animation #funny #stickman",
            "tags": tags, "video": final.name, "rival": color}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {final}  ({audio_len(final):.1f}s)")

    if not MOCK:
        hist.append({"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "title": story["title"], "rival": color})
        HISTORY.write_text(json.dumps(hist[-200:], ensure_ascii=False, indent=2), encoding="utf-8")
        maybe_upload(final, meta)


if __name__ == "__main__":
    main()
