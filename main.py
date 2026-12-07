import os
import json
import math
import time
import asyncio
import subprocess
import tempfile
import shutil
import urllib.request
from PIL import Image, ImageDraw, ImageFont
import edge_tts
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

# --- CONFIGURATION ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

YT_CLIENT_ID = os.environ.get("YOUTUBE_CLIENT_ID") or os.environ.get("YT_CLIENT_ID")
YT_CLIENT_SECRET = os.environ.get("YOUTUBE_CLIENT_SECRET") or os.environ.get("YT_CLIENT_SECRET")
YT_REFRESH_TOKEN = os.environ.get("YOUTUBE_REFRESH_TOKEN") or os.environ.get("YT_REFRESH_TOKEN")

ENABLE_YOUTUBE_UPLOAD = (os.environ.get("ENABLE_YOUTUBE_UPLOAD", "false").strip().lower() == "true")
PRIVACY_STATUS = os.environ.get("YOUTUBE_PRIVACY", "private")

WIDTH, HEIGHT = 1080, 1920
FPS = 30
VOICE = "en-US-AndrewNeural"
GEMINI_TEXT_MODELS = [
    os.environ.get("GEMINI_TEXT_MODEL") or "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

FLOW_DIR = os.environ.get("FLOW_ASSETS_DIR", "flow_assets")
FIRST_VIDEO_JSON = "first_video.json"
HISTORY_FILE = "history.json"
OUTPUT_MP4 = "final_stickman_short.mp4"
STORYBOARD_JSON = "storyboard_test.json"


def _clean_url(raw_url):
    return (raw_url or "").strip().lstrip("[").rstrip("]")


# --- 1. GENERATE OR LOAD STORYBOARD ---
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

    max_scenes_env = (os.environ.get("N_SCENES") or "").strip()
    if max_scenes_env.isdigit():
        data["scenes"] = data["scenes"][:max(1, int(max_scenes_env))]

    data.setdefault("title", f"{data['topic']} #Shorts")
    data.setdefault("description", f"{data['topic']}\n#Shorts #Stickman")
    data.setdefault("tags", ["stickman", "animation", "psychology", "shorts", "storytime"])

    if data["topic"] not in past_topics:
        past_topics.append(data["topic"])
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(past_topics, f, indent=2)

    return data


def _build_storyboard_prompt(past_topics):
    return f"""
    Create a viral, punchy 35-45 second Stickman / Cartoon Shorts script about human psychology, money habits, or clever life lessons.
    Avoid these already covered topics: {past_topics[-15:]}

    Return ONLY valid JSON with this exact schema:
    {{
      "topic": "Short topic summary",
      "title": "Catchy YouTube Title with #Shorts",
      "description": "Engaging 2-line description with hashtags",
      "tags": ["stickman", "animation", "psychology", "shorts", "storytime"],
      "scenes": [
        {{
          "narration": "1-2 short spoken sentences for this scene.",
          "image_prompt": "Short visual action description for Google Flow."
        }}
      ]
    }}
    Include 5 to 6 scenes total.
    """


def _try_gemini_storyboard(prompt):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=30000),
    )
    errors = []
    for model_name in GEMINI_TEXT_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            txt = getattr(resp, "text", None) or ""
            if txt.strip():
                return txt
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")
    raise RuntimeError(" | ".join(errors))


def _try_openai_compatible_storyboard(url, api_key, model, prompt, extra_headers=None):
    if not api_key:
        raise RuntimeError(f"API key not set for {model}")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", **(extra_headers or {})}
    payload = {
        "model": model,
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Output strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(_clean_url(url), data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def generate_storyboard():
    past_topics = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            past_topics = json.load(f)

    if os.path.exists(FIRST_VIDEO_JSON):
        with open(FIRST_VIDEO_JSON, "r", encoding="utf-8") as f:
            raw_first = f.read()
        data = _parse_and_validate_storyboard(raw_first, past_topics)
        print(f"    Loaded custom script from {FIRST_VIDEO_JSON}")
        return data

    prompt = _build_storyboard_prompt(past_topics)
    providers = [
        ("Gemini", lambda: _try_gemini_storyboard(prompt)),
        ("Groq", lambda: _try_openai_compatible_storyboard(
            "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)", GROQ_API_KEY, "llama-3.3-70b-versatile", prompt
        )),
        ("OpenRouter", lambda: _try_openai_compatible_storyboard(
            "[https://openrouter.ai/api/v1/chat/completions](https://openrouter.ai/api/v1/chat/completions)", OPENROUTER_API_KEY, "openrouter/free", prompt,
            extra_headers={"HTTP-Referer": "[https://github.com](https://github.com)", "X-Title": "Stickman Flow Auto"},
        )),
    ]

    errors = []
    for name, fn in providers:
        try:
            data = _parse_and_validate_storyboard(fn(), past_topics)
            print(f"    Storyboard generated via {name}")
            return data
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All storyboard providers failed: " + " | ".join(errors))


# --- 2. GENERATE AUDIO ---
def get_audio_duration(filepath):
    if not os.path.exists(filepath) or os.path.getsize(filepath) < 500:
        return 0.0
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", filepath]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        return 0.0
    try:
        dur = float(res.stdout.strip())
        return dur if math.isfinite(dur) and dur > 0.2 else 0.0
    except ValueError:
        return 0.0


async def synthesize_scene_audio(text, out_mp3):
    for attempt in range(3):
        try:
            await edge_tts.Communicate(text, VOICE, rate="+6%").save(out_mp3)
            dur = get_audio_duration(out_mp3)
            if dur > 0.3:
                return dur
        except Exception:
            time.sleep(1.0)
    if gTTS is not None:
        gTTS(text=text, lang="en", slow=False).save(out_mp3)
        dur = get_audio_duration(out_mp3)
        if dur > 0.3:
            return dur
    raise RuntimeError(f"Audio failed for: {text[:50]}")


# --- 3. CAPTION OVERLAY + GOOGLE FLOW ASSET PICKER ---
def _get_font(size=46):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _wrap_lines(draw, text, font, max_width):
    words = (text or "").split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:4]


def create_caption_overlay_png(narration_text, out_png):
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _get_font(44)
    lines = _wrap_lines(draw, narration_text, font, WIDTH - 180)
    if not lines:
        overlay.save(out_png)
        return

    line_h = 60
    box_h = len(lines) * line_h + 44
    box_bottom = HEIGHT - 230  # YouTube Shorts player UI se upar safe zone
    box_top = box_bottom - box_h

    draw.rounded_rectangle(
        [60, box_top, WIDTH - 60, box_bottom],
        radius=26,
        fill=(10, 14, 24, 205),
        outline=(255, 215, 64, 235),
        width=4,
    )

    y = box_top + 22
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        x = (WIDTH - tw) // 2
        draw.text((x + 3, y + 3), line, font=font, fill=(0, 0, 0, 230))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h

    overlay.save(out_png)


def _list_flow_assets(folder_path):
    if not folder_path or not os.path.isdir(folder_path):
        return []
    valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm")
    files = []
    for name in sorted(os.listdir(folder_path)):
        full = os.path.join(folder_path, name)
        if os.path.isfile(full) and name.lower().endswith(valid_exts):
            files.append(full)
    return files


def resolve_scene_asset(scene, scene_idx, tmp_dir, flow_files):
    chosen = None
    target_tokens = [f"scene_{scene_idx + 1}", f"scene{scene_idx + 1}", f"scene_{scene_idx}", f"scene{scene_idx}"]
    for path in flow_files:
        base_no_ext = os.path.splitext(os.path.basename(path))[0].lower()
        if any(tok in base_no_ext for tok in target_tokens):
            chosen = path
            break

    if not chosen and flow_files:
        chosen = flow_files[scene_idx % len(flow_files)]

    if chosen:
        ext = os.path.splitext(chosen)[1].lower()
        if ext in (".mp4", ".mov", ".webm"):
            print(f"    Using Google Flow clip: {os.path.basename(chosen)}")
            return ("video", chosen)
        out_png = os.path.join(tmp_dir, f"bg_{scene_idx}.png")
        img = Image.open(chosen).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        img.save(out_png)
        print(f"    Using Google Flow image: {os.path.basename(chosen)}")
        return ("image", out_png)

    bg_colors = [(22, 30, 52), (32, 26, 48), (20, 40, 46)]
    out_png = os.path.join(tmp_dir, f"bg_{scene_idx}.png")
    Image.new("RGB", (WIDTH, HEIGHT), bg_colors[scene_idx % len(bg_colors)]).save(out_png)
    print(f"    No file in '{FLOW_DIR}', used clean background")
    return ("image", out_png)


# --- 4. ASSEMBLE VIDEO WITH SUBTITLES ---
async def build_video(storyboard, output_mp4):
    tmp_dir = tempfile.mkdtemp()
    segment_files = []
    flow_files = _list_flow_assets(FLOW_DIR)
    print(f"    Flow assets found in '{FLOW_DIR}': {len(flow_files)}")

    try:
        for idx, scene in enumerate(storyboard["scenes"]):
            print(f"  Scene {idx + 1}/{len(storyboard['scenes'])}:")
            audio_path = os.path.join(tmp_dir, f"scene_{idx}.mp3")
            caption_png = os.path.join(tmp_dir, f"cap_{idx}.png")
            seg_mp4 = os.path.join(tmp_dir, f"seg_{idx}.mp4")

            audio_dur = await synthesize_scene_audio(scene["narration"], audio_path)
            duration = audio_dur + 0.35
            total_frames = max(1, int(duration * FPS))

            create_caption_overlay_png(scene["narration"], caption_png)
            kind, asset_path = resolve_scene_asset(scene, idx, tmp_dir, flow_files)

            if kind == "video":
                subprocess.run([
                    "ffmpeg", "-y",
                    "-stream_loop", "-1", "-i", asset_path,
                    "-loop", "1", "-i", caption_png,
                    "-i", audio_path,
                    "-filter_complex", (
                        f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                        f"crop={WIDTH}:{HEIGHT},fps={FPS}[bg];"
                        f"[bg][1:v]overlay=0:0:shortest=1,format=yuv420p[v]"
                    ),
                    "-map", "[v]", "-map", "2:a",
                    "-t", f"{duration:.2f}",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                    "-shortest", seg_mp4
                ], check=True)
            else:
                zoom_expr = "min(zoom+0.0007,1.10)" if idx % 2 == 0 else "if(eq(on,1),1.08,max(zoom-0.0006,1.0))"
                subprocess.run([
                    "ffmpeg", "-y",
                    "-loop", "1", "-i", asset_path,
                    "-loop", "1", "-i", caption_png,
                    "-i", audio_path,
                    "-filter_complex", (
                        f"[0:v]scale={WIDTH * 2}:{HEIGHT * 2},"
                        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                        f"d={total_frames}:s={WIDTH}x{HEIGHT}:fps={FPS}[bg];"
                        f"[bg][1:v]overlay=0:0:shortest=1,format=yuv420p[v]"
                    ),
                    "-map", "[v]", "-map", "2:a",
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
    response = youtube.videos().insert(part="snippet,status", body=body, media_body=media).execute()
    print(f"Uploaded successfully! Video ID: {response['id']} ({PRIVACY_STATUS})")


async def main():
    print("1. Loading/Generating storyboard...")
    storyboard = generate_storyboard()
    print(f"Topic: {storyboard['topic']}")
    with open(STORYBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    print("2. Building video from Google Flow folder + voiceover + captions...")
    await build_video(storyboard, OUTPUT_MP4)

    if ENABLE_YOUTUBE_UPLOAD:
        print("3. Uploading to YouTube...")
        upload_to_youtube(OUTPUT_MP4, storyboard)
    else:
        print("3. Skipping YouTube upload (ENABLE_YOUTUBE_UPLOAD=false). Test video ready.")


if __name__ == "__main__":
    asyncio.run(main())
