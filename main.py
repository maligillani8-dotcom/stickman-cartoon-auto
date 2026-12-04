import os
import json
import math
import time
import base64
import asyncio
import urllib.parse
import urllib.request
import subprocess
import tempfile
import shutil
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
import edge_tts
from huggingface_hub import InferenceClient
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- CONFIGURATION ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
POLLINATIONS_API_KEY = os.environ.get("POLLINATIONS_API_KEY")
HF_API_KEY = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")

YT_CLIENT_ID = os.environ.get("YT_CLIENT_ID")
YT_CLIENT_SECRET = os.environ.get("YT_CLIENT_SECRET")
YT_REFRESH_TOKEN = os.environ.get("YT_REFRESH_TOKEN")

# Jab sirf test karna ho to False rakhein; live upload ke liye True kar dein
ENABLE_YOUTUBE_UPLOAD = False
PRIVACY_STATUS = "private"  # "private" | "unlisted" | "public"

WIDTH, HEIGHT = 1080, 1920  # YouTube Shorts (9:16)
FPS = 30
VOICE = "en-US-AndrewNeural"
IMAGE_GEN_MODEL = "gemini-2.5-flash-image"
HF_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"
HF_PROVIDER = "fal-ai"
HISTORY_FILE = "history.json"
OUTPUT_MP4 = "final_stickman_short.mp4"
STORYBOARD_JSON = "storyboard_test.json"

STYLE_ANCHOR = (
    "2D illustrated comic cartoon style in 9:16 vertical aspect ratio, round white cartoon heads "
    "with expressive eyes, eyebrows, and mouths, thin black stick limbs, colored t-shirts, "
    "rich atmospheric background with lighting, funny or ironic visual storytelling, crisp outlines, "
    "no watermarks, no random text boxes."
)


def _clean_url(raw_url):
    return (raw_url or "").strip().lstrip("[").rstrip("]")


# --- JSON HELPER ---
def _parse_and_validate_storyboard(raw_text, past_topics):
    text = (raw_text or "").strip()
    if not text:
        raise RuntimeError("Empty response from LLM.")

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    data = json.loads(text)
    if not isinstance(data, dict) or "topic" not in data or "scenes" not in data:
        raise RuntimeError(f"Unexpected storyboard structure: {data}")
    if not isinstance(data["scenes"], list) or len(data["scenes"]) == 0:
        raise RuntimeError("Storyboard has no scenes.")

    data.setdefault("title", f"{data['topic']} #Shorts")
    data.setdefault("description", f"{data['topic']}\n#Shorts #Stickman")
    data.setdefault("tags", ["stickman", "animation", "psychology", "shorts", "storytime"])

    past_topics.append(data["topic"])
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(past_topics, f, indent=2)

    return data


def _http_post_json(url, payload, headers, timeout=60):
    clean_url = _clean_url(url)
    data_bytes = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(clean_url, data=data_bytes, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_storyboard_prompt(past_topics):
    return f"""
    Create a viral, punchy 35-45 second Stickman / Cartoon Shorts script about human psychology, money habits, or clever life lessons.
    Avoid these already covered topics: {past_topics[-15:]}

    For EACH scene, write a vivid visual description ("image_prompt") showing characters with round white heads,
    thin black arms and legs, wearing t-shirts, inside a detailed scene setting that visually illustrates the joke or point.

    Return ONLY valid JSON with this exact schema:
    {{
      "topic": "Short topic summary",
      "title": "Catchy YouTube Title with #Shorts",
      "description": "Engaging 2-line description with hashtags",
      "tags": ["stickman", "animation", "psychology", "shorts", "storytime"],
      "scenes": [
        {{
          "narration": "1-2 short spoken sentences for this scene.",
          "image_prompt": "Detailed visual action and setting for this scene."
        }}
      ]
    }}
    Include 5 to 6 scenes total.
    """


# --- 1. GENERATE STORYBOARD (GEMINI -> GROQ -> OPENROUTER -> OPENAI) ---
def _try_gemini_storyboard(prompt):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    client = genai.Client(api_key=GEMINI_API_KEY)
    for attempt in range(1, 3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return getattr(response, "text", None) or ""
        except Exception as exc:
            msg = str(exc)
            if attempt < 2 and ("503" in msg or "UNAVAILABLE" in msg or "429" in msg):
                time.sleep(2.0)
                continue
            raise


def _try_openai_compatible_storyboard(url, api_key, model, prompt, extra_headers=None):
    if not api_key:
        raise RuntimeError(f"API key not set for {model}")
    headers = {"Authorization": f"Bearer {api_key}", **(extra_headers or {})}
    payload = {
        "model": model,
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that outputs strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    res = _http_post_json(url, payload, headers, timeout=60)
    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices returned from {model}")
    return choices[0].get("message", {}).get("content", "")


def generate_storyboard():
    past_topics = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            past_topics = json.load(f)

    prompt = _build_storyboard_prompt(past_topics)

    providers = [
        ("Gemini", lambda: _try_gemini_storyboard(prompt)),
        ("Groq", lambda: _try_openai_compatible_storyboard(
            "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)",
            GROQ_API_KEY,
            "llama-3.3-70b-versatile",
            prompt,
        )),
        ("OpenRouter", lambda: _try_openai_compatible_storyboard(
            "[https://openrouter.ai/api/v1/chat/completions](https://openrouter.ai/api/v1/chat/completions)",
            OPENROUTER_API_KEY,
            "openrouter/free",
            prompt,
            extra_headers={"HTTP-Referer": "[https://github.com](https://github.com)", "X-Title": "Stickman Auto"},
        )),
        ("OpenAI", lambda: _try_openai_compatible_storyboard(
            "[https://api.openai.com/v1/chat/completions](https://api.openai.com/v1/chat/completions)",
            OPENAI_API_KEY,
            "gpt-4o-mini",
            prompt,
        )),
    ]

    errors = []
    for name, fn in providers:
        try:
            raw_text = fn()
            data = _parse_and_validate_storyboard(raw_text, past_topics)
            print(f"    Storyboard generated via {name}")
            return data
        except Exception as exc:
            print(f"    [Storyboard {name} skipped] {exc}")
            errors.append(f"{name}: {exc}")

    raise RuntimeError("All storyboard providers failed: " + " | ".join(errors))


# --- 2. GENERATE AUDIO PER SCENE (WITH FALLBACKS) ---
def get_audio_duration(filepath):
    if not os.path.exists(filepath) or os.path.getsize(filepath) < 500:
        return 0.0
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", filepath
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        return 0.0
    try:
        dur = float(result.stdout.strip())
        return dur if math.isfinite(dur) and dur > 0.2 else 0.0
    except ValueError:
        return 0.0


async def _try_edge_tts(text, out_mp3):
    for attempt in range(3):
        try:
            communicate = edge_tts.Communicate(text, VOICE, rate="+6%")
            await communicate.save(out_mp3)
            if get_audio_duration(out_mp3) > 0.3:
                return "edge-tts"
        except Exception as exc:
            print(f"    [edge-tts retry {attempt + 1}] {exc}")
        time.sleep(1.2)
    return None


def _try_gtts(text, out_mp3):
    try:
        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(out_mp3)
        if get_audio_duration(out_mp3) > 0.3:
            return "gTTS"
    except Exception as exc:
        print(f"    [gTTS fallback failed] {exc}")
    return None


def _try_espeak_fallback(text, out_mp3):
    wav_tmp = out_mp3 + ".wav"
    try:
        subprocess.run(["espeak", "-s", "165", "-w", wav_tmp, text], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-i", wav_tmp,
            "-c:a", "aac", "-b:a", "128k", out_mp3
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if get_audio_duration(out_mp3) > 0.3:
            return "espeak"
    except Exception:
        pass
    finally:
        if os.path.exists(wav_tmp):
            os.remove(wav_tmp)
    return None


async def synthesize_scene_audio(text, out_mp3):
    engine = await _try_edge_tts(text, out_mp3)
    if not engine:
        engine = _try_gtts(text, out_mp3)
    if not engine:
        engine = _try_espeak_fallback(text, out_mp3)

    duration = get_audio_duration(out_mp3)
    if not engine or duration <= 0.2:
        raise RuntimeError(f"Failed to synthesize valid audio for scene: {text[:60]}")

    print(f"    Audio ready via {engine} ({duration:.2f}s)")
    return duration


# --- 3. GENERATE SCENE ILLUSTRATION (GEMINI -> POLLINATIONS -> HUGGING FACE -> OPENAI -> PILLOW) ---
def _save_resized_image_bytes(raw_bytes, out_png):
    with open(out_png, "wb") as f:
        f.write(raw_bytes)
    img = Image.open(out_png).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    img.save(out_png)


def _draw_comic_character(draw, cx, ground_y, shirt_color, mood="normal", arm_raise=False):
    draw.line([(cx - 10, ground_y - 230), (cx - 75, ground_y)], fill=(20, 20, 20), width=16)
    draw.line([(cx + 10, ground_y - 230), (cx + 75, ground_y)], fill=(20, 20, 20), width=16)

    shoulder_y = ground_y - 395
    if arm_raise:
        draw.line([(cx - 85, shoulder_y), (cx - 175, shoulder_y - 120)], fill=(20, 20, 20), width=14)
        draw.line([(cx + 85, shoulder_y), (cx + 175, shoulder_y - 95)], fill=(20, 20, 20), width=14)
    else:
        draw.line([(cx - 85, shoulder_y), (cx - 155, shoulder_y + 75)], fill=(20, 20, 20), width=14)
        draw.line([(cx + 85, shoulder_y), (cx + 155, shoulder_y + 75)], fill=(20, 20, 20), width=14)

    draw.rounded_rectangle(
        [cx - 90, ground_y - 425, cx + 90, ground_y - 225],
        radius=26,
        fill=shirt_color,
        outline=(20, 20, 20),
        width=10,
    )

    head_cy = ground_y - 535
    r = 95
    draw.ellipse([cx - r, head_cy - r, cx + r, head_cy + r], fill=(255, 255, 255), outline=(20, 20, 20), width=12)

    draw.ellipse([cx - 42, head_cy - 22, cx - 16, head_cy + 4], fill=(20, 20, 20))
    draw.ellipse([cx + 16, head_cy - 22, cx + 42, head_cy + 4], fill=(20, 20, 20))

    if mood == "shocked":
        draw.line([(cx - 48, head_cy - 44), (cx - 14, head_cy - 54)], fill=(20, 20, 20), width=7)
        draw.line([(cx + 14, head_cy - 54), (cx + 48, head_cy - 44)], fill=(20, 20, 20), width=7)
        draw.ellipse([cx - 22, head_cy + 24, cx + 22, head_cy + 62], fill=(20, 20, 20))
    elif mood == "thinking":
        draw.line([(cx - 48, head_cy - 42), (cx - 14, head_cy - 36)], fill=(20, 20, 20), width=7)
        draw.line([(cx + 14, head_cy - 52), (cx + 48, head_cy - 36)], fill=(20, 20, 20), width=7)
        draw.line([(cx - 26, head_cy + 42), (cx + 26, head_cy + 36)], fill=(20, 20, 20), width=7)
    else:
        draw.line([(cx - 48, head_cy - 40), (cx - 14, head_cy - 40)], fill=(20, 20, 20), width=7)
        draw.line([(cx + 14, head_cy - 40), (cx + 48, head_cy - 40)], fill=(20, 20, 20), width=7)
        draw.arc([cx - 34, head_cy + 12, cx + 34, head_cy + 52], 10, 170, fill=(20, 20, 20), width=8)


def _fallback_scene_image(scene_text, out_png, scene_idx=0):
    palettes = [
        ((24, 32, 56), (42, 56, 92), (255, 196, 36), (72, 185, 255)),
        ((32, 26, 52), (58, 46, 88), (255, 118, 94), (96, 224, 168)),
        ((22, 42, 48), (38, 72, 82), (255, 206, 64), (255, 138, 101)),
    ]
    bg_top, bg_bot, shirt1, shirt2 = palettes[scene_idx % len(palettes)]

    img = Image.new("RGB", (WIDTH, HEIGHT), bg_top)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 920, WIDTH, HEIGHT], fill=bg_bot)
    draw.rectangle([28, 28, WIDTH - 28, HEIGHT - 28], outline=(245, 248, 255), width=8)

    ground_y = 1320
    draw.rectangle([60, ground_y, WIDTH - 60, ground_y + 18], fill=(235, 240, 250))

    moods = ["normal", "thinking", "shocked"]
    mood = moods[scene_idx % len(moods)]
    _draw_comic_character(draw, WIDTH // 2 - 170, ground_y, shirt1, mood=mood, arm_raise=(scene_idx % 2 == 0))
    _draw_comic_character(draw, WIDTH // 2 + 170, ground_y, shirt2, mood="normal", arm_raise=(scene_idx % 2 == 1))

    draw.rounded_rectangle([70, 1410, WIDTH - 70, 1760], radius=28, fill=(16, 20, 34), outline=(255, 255, 255), width=4)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        font = ImageFont.load_default()

    words = scene_text.split()
    lines, current = [], ""
    for w in words:
        test = f"{current} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= WIDTH - 220:
            current = test
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)

    y = 1455
    for line in lines[:4]:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        draw.text(((WIDTH - w) // 2, y), line, font=font, fill=(255, 255, 255))
        y += 62

    img.save(out_png)


def _try_gemini_image(full_prompt, out_png):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(
        model=IMAGE_GEN_MODEL,
        contents=full_prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for cand in (getattr(resp, "candidates", None) or []):
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                _save_resized_image_bytes(inline_data.data, out_png)
                return IMAGE_GEN_MODEL
    raise RuntimeError("No image inline_data returned by Gemini")


def _try_pollinations_image(full_prompt, out_png, seed=42):
    encoded_prompt = urllib.parse.quote(full_prompt[:900])
    url = _clean_url(
        f"[https://image.pollinations.ai/prompt/](https://image.pollinations.ai/prompt/){encoded_prompt}?width={WIDTH}&height={HEIGHT}&seed={seed}&nologo=true"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    if POLLINATIONS_API_KEY:
        headers["Authorization"] = f"Bearer {POLLINATIONS_API_KEY.strip()}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=90) as resp:
        img_bytes = resp.read()
    if not img_bytes or len(img_bytes) < 2000:
        raise RuntimeError("Pollinations returned empty or tiny image")
    _save_resized_image_bytes(img_bytes, out_png)
    return "Pollinations"


def _try_huggingface_image(full_prompt, out_png):
    hf_token = (HF_API_KEY or "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN not set")
    client = InferenceClient(
        provider=HF_PROVIDER,
        api_key=hf_token,
    )
    img = client.text_to_image(
        full_prompt[:950],
        model=HF_IMAGE_MODEL,
    )
    if img is None:
        raise RuntimeError("Hugging Face returned no image")
    img = img.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    img.save(out_png)
    return f"HuggingFace ({HF_PROVIDER}/{HF_IMAGE_MODEL})"


def _try_openai_image(full_prompt, out_png):
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")
    res = _http_post_json(
        "[https://api.openai.com/v1/images/generations](https://api.openai.com/v1/images/generations)",
        {
            "model": "dall-e-3",
            "prompt": full_prompt[:1000],
            "size": "1024x1792",
        },
        {"Authorization": f"Bearer {OPENAI_API_KEY.strip()}"},
        timeout=90,
    )
    data = res.get("data") or []
    if not data:
        raise RuntimeError("No image data from OpenAI")
    if data[0].get("b64_json"):
        _save_resized_image_bytes(base64.b64decode(data[0]["b64_json"]), out_png)
        return "OpenAI Images"
    if data[0].get("url"):
        img_url = _clean_url(data[0]["url"])
        with urllib.request.urlopen(img_url, timeout=60) as resp:
            _save_resized_image_bytes(resp.read(), out_png)
        return "OpenAI Images"
    raise RuntimeError("OpenAI image response missing b64_json/url")


def generate_scene_image(scene, out_png, scene_idx=0):
    scene_desc = scene.get("image_prompt") or scene.get("narration", "")
    full_prompt = f"{STYLE_ANCHOR} Scene action: {scene_desc}"

    image_providers = [
        ("Gemini Image", lambda: _try_gemini_image(full_prompt, out_png)),
        ("Pollinations", lambda: _try_pollinations_image(full_prompt, out_png, seed=100 + scene_idx)),
        ("Hugging Face", lambda: _try_huggingface_image(full_prompt, out_png)),
        ("OpenAI Image", lambda: _try_openai_image(full_prompt, out_png)),
    ]

    for name, fn in image_providers:
        try:
            used = fn()
            print(f"    Scene image ready via {used}")
            return
        except Exception as exc:
            print(f"    [{name} fallback] {exc}")

    _fallback_scene_image(scene_desc, out_png, scene_idx=scene_idx)
    print("    Scene image ready via fallback renderer")


# --- 4. ASSEMBLE FULL VIDEO WITH MOTION + AUDIO ---
async def build_video(storyboard, output_mp4):
    tmp_dir = tempfile.mkdtemp()
    segment_files = []

    try:
        for idx, scene in enumerate(storyboard["scenes"]):
            print(f"  Scene {idx + 1}/{len(storyboard['scenes'])}:")
            audio_path = os.path.join(tmp_dir, f"scene_{idx}.mp3")
            img_path = os.path.join(tmp_dir, f"scene_{idx}.png")

            audio_dur = await synthesize_scene_audio(scene["narration"], audio_path)
            duration = audio_dur + 0.35
            total_frames = max(1, int(duration * FPS))

            generate_scene_image(scene, img_path, scene_idx=idx)

            zoom_expr = "min(zoom+0.0008,1.12)" if idx % 2 == 0 else "if(eq(on,1),1.10,max(zoom-0.0007,1.0))"
            seg_mp4 = os.path.join(tmp_dir, f"seg_{idx}.mp4")

            subprocess.run([
                "ffmpeg", "-y",
                "-loop", "1", "-i", img_path,
                "-i", audio_path,
                "-vf", (
                    f"scale={WIDTH * 2}:{HEIGHT * 2},"
                    f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={total_frames}:s={WIDTH}x{HEIGHT}:fps={FPS},"
                    f"format=yuv420p"
                ),
                "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                "-shortest", seg_mp4
            ], check=True)
            segment_files.append(seg_mp4)

        concat_txt = os.path.join(tmp_dir, "concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for seg in segment_files:
                f.write(f"file '{seg}'\n")

        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_txt, "-c", "copy", output_mp4
        ], check=True)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# --- 5. UPLOAD TO YOUTUBE ---
def upload_to_youtube(video_path, storyboard):
    creds = Credentials(
        token=None,
        refresh_token=YT_REFRESH_TOKEN,
        token_uri=_clean_url("[https://oauth2.googleapis.com/token](https://oauth2.googleapis.com/token)"),
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
        scopes=[_clean_url("[https://www.googleapis.com/auth/youtube.upload](https://www.googleapis.com/auth/youtube.upload)")]
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": storyboard["title"][:100],
            "description": storyboard["description"],
            "tags": storyboard["tags"],
            "categoryId": "24"
        },
        "status": {
            "privacyStatus": PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False
        }
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    print(f"Uploaded successfully! Video ID: {response['id']} ({PRIVACY_STATUS})")


async def main():
    print("1. Generating storyboard & scene prompts...")
    storyboard = generate_storyboard()
    print(f"Topic: {storyboard['topic']}")
    with open(STORYBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    print("2. Generating scene visuals, voiceover & motion video...")
    await build_video(storyboard, OUTPUT_MP4)

    if ENABLE_YOUTUBE_UPLOAD:
        print("3. Uploading to YouTube...")
        upload_to_youtube(OUTPUT_MP4, storyboard)
    else:
        print("3. Skipping YouTube upload (ENABLE_YOUTUBE_UPLOAD=False). Test video ready.")


if __name__ == "__main__":
    asyncio.run(main())
