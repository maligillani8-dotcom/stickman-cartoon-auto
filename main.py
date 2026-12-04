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

ROOT = pathlib.Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "output"
HISTORY = ROOT / "history.json"
MUSIC_DIR = ROOT / "music"  # optional: put any .mp3 here for background music

W, H, FPS = 1080, 1920, 30
MOCK = os.getenv("MOCK") == "1"
NARRATION = os.getenv("NARRATION", "1") == "1"
VOICE = os.getenv("TTS_VOICE", "en-US-GuyNeural")
N_SCENES = int(os.getenv("N_SCENES", "6"))

COLORS = ["Golden", "Red", "Blue", "Green", "Orange", "Pink", "Purple", "Yellow"]

STYLE = (
    "funny 2D cartoon illustration, vertical 9:16 composition, bold clean outlines, "
    "bright saturated colors, detailed colorful background, expressive faces, "
    "no text, no letters, no watermark"
)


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
              "messages": [{"role": "user", "content": prompt}],
              "response_format": {"type": "json_object"}},
        timeout=120,
    )
    check(r)
    return r.json()["choices"][0]["message"]["content"]


def call_gemini(prompt):
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}],
              "generationConfig": {"responseMimeType": "application/json", "temperature": 1.0}},
        timeout=120,
    )
    check(r)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def call_groq(prompt):
    return _openai_compat("https://api.groq.com/openai/v1/chat/completions",
                          os.environ["GROQ_API_KEY"],
                          os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), prompt)


def call_pollinations_text(prompt):
    return _openai_compat("https://gen.pollinations.ai/v1/chat/completions",
                          os.environ["POLLINATIONS_API_KEY"], "openai", prompt)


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
    prompt = build_story_prompt(color, past)
    providers = [("gemini", call_gemini, "GEMINI_API_KEY"),
                 ("groq", call_groq, "GROQ_API_KEY"),
                 ("pollinations", call_pollinations_text, "POLLINATIONS_API_KEY")]
    for name, fn, env in providers:
        if not os.getenv(env):
            continue
        try:
            story = validate_story(extract_json(fn(prompt)))
            print(f"[story] ok via {name}: {story['title']}")
            return story
        except Exception as e:
            print(f"[story] {name} failed: {e}")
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


def gen_pollinations(prompt: str, seed: int) -> bytes:
    key = os.getenv("POLLINATIONS_API_KEY")
    r = requests.get(
        "https://gen.pollinations.ai/image/" + urllib.parse.quote(prompt, safe=""),
        params={"model": os.getenv("POLLINATIONS_MODEL", "flux"),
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


def make_image(prompt: str, color: str, idx: int) -> pathlib.Path:
    path = WORK / f"scene{idx:02d}.png"
    if MOCK:
        img = mock_image(idx)
    else:
        full = f"{prompt.strip()} {characters(color)} {STYLE}"
        raw, last_err = None, None
        for attempt in range(3):
            try:
                raw = gen_pollinations(full, random.randint(1, 10**6))
                break
            except Exception as e:
                last_err = e
                print(f"[image {idx}] pollinations attempt {attempt + 1} failed: {e}")
                time.sleep(6 * (attempt + 1))
        if raw is None and os.getenv("HF_TOKEN"):
            try:
                raw = gen_hf(full)
            except Exception as e:
                last_err = e
                print(f"[image {idx}] HF fallback failed: {e}")
        if raw is None:
            raise RuntimeError(f"image {idx} failed: {last_err}")
        tmp = WORK / f"raw{idx:02d}.bin"
        tmp.write_bytes(raw)
        img = Image.open(tmp).convert("RGB")
    fit_cover(img, 1620, 2880).save(path)  # 1.5x for smooth zoom
    time.sleep(2)
    return path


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
        y = 1250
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

    story = mock_story(color) if MOCK else generate_story(color, past_titles(hist))

    segs = []
    for i, sc in enumerate(story["scenes"], 1):
        print(f"[scene {i}/{len(story['scenes'])}] {sc['caption']}")
        img = make_image(sc["image_prompt"], color, i)
        cap = caption_png(sc["caption"], i)
        voice = make_voice(sc["narration"], i)
        dur = max(3.0, audio_len(voice) + 0.5) if voice else 3.5
        seg = WORK / f"seg{i:02d}.mp4"
        render_segment(img, cap, voice, dur, seg)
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
