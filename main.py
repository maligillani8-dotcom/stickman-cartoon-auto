import os
import json
import math
import random
import time
import asyncio
import subprocess
import tempfile
import shutil
import urllib.request
from PIL import Image, ImageDraw, ImageFont
import rig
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
VOICE = "ur-PK-AsadNeural"
SECOND_VOICE = "ur-PK-UzmaNeural"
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

    # Test phase uses a curated funny-topic list; no generic narrator story prompts.
    topic_file = os.environ.get("TOPIC_LIST_FILE", "topic_list.json")
    if os.path.exists(topic_file):
        with open(topic_file, "r", encoding="utf-8") as f:
            topic_data = json.load(f)
        choices = topic_data.get("topics", [])
        if not choices:
            raise RuntimeError("topic_list.json contains no topics")
        requested = (os.environ.get("STICKMAN_TOPIC") or "random").strip()
        if requested and requested.lower() != "random":
            selected = next((x for x in choices if x["topic"] == requested), None)
            if selected is None:
                raise RuntimeError(f"Unknown selected topic: {requested}")
        else:
            unused = [x for x in choices if x["topic"] not in past_topics]
            selected = random.choice(unused or choices)
        data = dict(selected)
        data.setdefault("title", data["topic"] + " #Shorts")
        data.setdefault("description", data["topic"] + " #Stickman #Funny #Shorts")
        data.setdefault("tags", ["stickman", "funny", "cartoon", "animation", "shorts"])
        data["scenes"] = data["scenes"][:max(1, int(os.environ.get("N_SCENES") or len(data["scenes"])))]
        if data["topic"] not in past_topics:
            past_topics.append(data["topic"])
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(past_topics, f, indent=2, ensure_ascii=False)
        print("    Selected funny topic: " + data["topic"])
        return data

    raise RuntimeError("topic_list.json is missing; refusing to fall back to the old fixed camping story.")


# --- 2. GENERATE AUDIO ---
def extract_cartoon_lipsync_curves(audio_path, work_dir):
    """Use Cartoon Lip Sync's offline CLI to analyse speech into continuous mouth curves."""
    exe = (os.environ.get("CARTOON_LIPSYNC_EXE") or "").strip().strip('"')
    required = os.environ.get("CARTOON_LIPSYNC_REQUIRED", "false").strip().lower() == "true"
    if not exe:
        if required:
            raise RuntimeError("CARTOON_LIPSYNC_EXE is required but was not configured.")
        print("    Cartoon Lip Sync CLI not configured; using built-in mouth animation.")
        return None
    if not os.path.isfile(exe):
        message = f"Cartoon Lip Sync executable not found: {exe}"
        if required:
            raise RuntimeError(message)
        print("    " + message + "; using built-in mouth animation.")
        return None

    curves_path = os.path.join(work_dir, "mouth_curves.json")
    result = subprocess.run(
        [exe, "curves", audio_path, curves_path, "--filter"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not os.path.isfile(curves_path):
        details = (result.stderr or result.stdout or "No CLI details returned.")[-3000:]
        if required:
            raise RuntimeError(f"Cartoon Lip Sync curve analysis failed: {details}")
        print(f"    Cartoon Lip Sync analysis failed; using built-in mouth animation: {details}")
        return None

    try:
        with open(curves_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data.get("curves")
        rate = float(data.get("rate_hz", 0))
        if not isinstance(samples, list) or not samples or rate <= 0:
            raise ValueError("Missing or invalid rate_hz/curves in CLI output.")
        if any(not isinstance(row, list) or len(row) < 3 for row in samples[:5]):
            raise ValueError("Unexpected mouth-curve sample format.")
        print(f"    Cartoon Lip Sync analysed {len(samples)} mouth samples at {rate:g} Hz.")
        return data
    except Exception as exc:
        if required:
            raise RuntimeError(f"Invalid Cartoon Lip Sync curve output: {exc}") from exc
        print(f"    Invalid Cartoon Lip Sync curve output; using built-in mouth animation: {exc}")
        return None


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


async def synthesize_scene_audio(text, out_mp3, voice=VOICE):
    for attempt in range(3):
        try:
            await edge_tts.Communicate(text, voice, rate="+3%").save(out_mp3)
            dur = get_audio_duration(out_mp3)
            if dur > 0.3:
                return dur
        except Exception:
            time.sleep(1.0)
    if gTTS is not None:
        gTTS(text=text, lang="ur", slow=False).save(out_mp3)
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




# --- 4A. REFERENCE-STYLE CARTOON BACKGROUND + RIG ANIMATION ---
def make_cartoon_background(scene, scene_idx):
    """Draw a detailed, scene-specific cartoon set with a clear horizon and foreground props."""
    from rig import FW, FH
    kind = (scene.get("background") or "park").lower()
    indoor = kind in {"supermarket", "office", "bedroom", "kitchen", "gym", "school"}
    bg = Image.new("RGBA", (FW, FH), (225, 230, 235, 255))
    d = ImageDraw.Draw(bg, "RGBA")
    if indoor:
        walls = {"supermarket": (190, 218, 235), "office": (196, 211, 226), "bedroom": (112, 105, 160), "kitchen": (232, 226, 207), "gym": (92, 105, 124), "school": (214, 224, 235)}
        floors = {"supermarket": (196, 177, 151), "office": (145, 126, 108), "bedroom": (100, 83, 132), "kitchen": (202, 188, 164), "gym": (72, 79, 91), "school": (166, 145, 119)}
        d.rectangle((0, 0, FW, 900), fill=walls.get(kind, (205, 215, 225)) + (255,))
        d.rectangle((0, 900, FW, FH), fill=floors.get(kind, (155, 140, 125)) + (255,))
        d.rectangle((0, 0, FW, 34), fill=(255, 255, 255, 45))
        d.line((0, 900, FW, 900), fill=(55, 55, 65, 210), width=6)
        for x in range(-250, FW + 250, 145):
            d.line((FW // 2, 900, x, FH), fill=(255, 255, 255, 34), width=2)
        for x in (145, 360, 575):
            d.rounded_rectangle((x - 48, 55, x + 48, 78), radius=10, fill=(255, 250, 215, 190))
            d.ellipse((x - 65, 68, x + 65, 105), fill=(255, 245, 190, 24))
    else:
        d.rectangle((0, 0, FW, 850), fill=(88, 166, 220, 255))
        d.rectangle((0, 0, FW, 300), fill=(112, 190, 235, 255))
        d.ellipse((520, 82, 635, 197), fill=(255, 230, 155, 255))
        d.ellipse((540, 68, 655, 185), fill=(112, 190, 235, 110))
        d.polygon([(0, 720), (130, 475), (265, 720), (420, 440), (610, 720), (720, 520), (720, 880), (0, 880)], fill=(82, 132, 157, 255))
        d.polygon([(0, 805), (150, 630), (300, 820), (500, 610), (720, 810), (720, 900), (0, 900)], fill=(55, 111, 91, 255))
        d.rectangle((0, 850, FW, FH), fill=(54, 150, 76, 255))
        for n in range(65):
            x = (n * 97 + scene_idx * 19) % FW
            y = 860 + ((n * 43) % 390)
            d.line((x, y, x + 5, y - 13), fill=(30, 115, 56, 170), width=3)
    if kind == "supermarket":
        d.rectangle((18, 300, 702, 790), fill=(215, 229, 238, 90))
        for y in (380, 545, 710):
            d.rectangle((20, y, 700, y + 20), fill=(105, 68, 45, 255), outline=(55, 42, 34, 255), width=4)
            for j in range(10):
                x = 35 + j * 65
                col = [(235, 75, 65, 255), (255, 190, 40, 255), (55, 145, 220, 255), (65, 180, 95, 255)][(j + scene_idx) % 4]
                d.rounded_rectangle((x, y - 88, x + 42, y - 2), radius=7, fill=col, outline=(45, 50, 55, 255), width=3)
                d.line((x + 7, y - 67, x + 35, y - 67), fill=(255, 255, 255, 170), width=3)
        d.rectangle((0, 825, FW, 900), fill=(165, 145, 125, 255))
        d.rectangle((0, 105, FW, 175), fill=(185, 35, 45, 255), outline=(70, 30, 30, 255), width=5)
        d.text((FW // 2, 140), "SUPERMARKET", anchor="mm", fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(80, 20, 20, 255))
        d.rectangle((545, 785, 690, 880), fill=(85, 95, 105, 255), outline=(40, 45, 50, 255), width=5)
        d.rectangle((565, 800, 670, 835), fill=(90, 190, 205, 255))
        d.rectangle((560, 845, 675, 860), fill=(235, 190, 65, 255))
    elif kind == "office":
        d.rectangle((45, 180, 275, 440), fill=(75, 145, 195, 255), outline=(55, 65, 80, 255), width=10)
        d.line((160, 185, 160, 435), fill=(225, 235, 240, 255), width=8)
        d.line((50, 310, 270, 310), fill=(225, 235, 240, 255), width=8)
        d.rectangle((490, 190, 675, 790), fill=(130, 95, 72, 255), outline=(65, 45, 35, 255), width=9)
        d.ellipse((635, 485, 653, 503), fill=(245, 195, 65, 255))
        d.rectangle((75, 625, 490, 665), fill=(112, 70, 45, 255))
        d.rectangle((105, 665, 135, 875), fill=(90, 58, 40, 255))
        d.rectangle((430, 665, 460, 875), fill=(90, 58, 40, 255))
        d.rounded_rectangle((210, 445, 400, 610), radius=12, fill=(35, 43, 57, 255), outline=(18, 24, 32, 255), width=8)
        d.rectangle((225, 460, 385, 585), fill=(85, 170, 210, 255))
        d.line((305, 585, 305, 620), fill=(35, 43, 57, 255), width=10)
        d.rectangle((260, 620, 350, 632), fill=(55, 62, 72, 255))
        d.rectangle((150, 585, 195, 615), fill=(245, 235, 205, 255))
    elif kind == "bedroom":
        d.rectangle((35, 170, 270, 455), fill=(42, 60, 112, 255), outline=(28, 30, 60, 255), width=9)
        d.line((152, 175, 152, 450), fill=(195, 205, 225, 255), width=6)
        d.line((40, 310, 265, 310), fill=(195, 205, 225, 255), width=6)
        d.rectangle((100, 685, 675, 900), fill=(95, 55, 130, 255), outline=(40, 25, 65, 255), width=8)
        d.rectangle((120, 610, 360, 755), fill=(242, 232, 210, 255), outline=(65, 45, 60, 255), width=6)
        d.rectangle((350, 770, 650, 885), fill=(48, 125, 170, 255))
        d.rectangle((445, 735, 570, 810), fill=(115, 75, 55, 255))
        d.rectangle((455, 655, 560, 735), fill=(115, 75, 55, 255))
        d.rectangle((470, 675, 545, 710), fill=(30, 38, 50, 255))
        d.text((507, 692), "7:00", anchor="mm", fill=(255, 245, 185, 255))
        d.ellipse((80, 620, 145, 685), fill=(255, 205, 90, 255))
        d.rectangle((108, 575, 117, 625), fill=(70, 50, 40, 255))
        d.polygon([(70, 580), (150, 580), (135, 540), (85, 540)], fill=(255, 205, 90, 255))
    elif kind == "kitchen":
        for x in (25, 190, 355, 520):
            d.rectangle((x, 260, x + 145, 490), fill=(232, 235, 225, 255), outline=(105, 110, 105, 255), width=6)
            d.line((x + 72, 265, x + 72, 485), fill=(175, 180, 170, 255), width=4)
            d.ellipse((x + 58, 365, x + 68, 375), fill=(80, 85, 90, 255))
        for y in (515, 565):
            d.line((0, y, FW, y), fill=(150, 155, 145, 110), width=3)
        d.rectangle((0, 610, FW, 660), fill=(105, 70, 50, 255))
        d.rectangle((0, 660, FW, 715), fill=(185, 185, 190, 255))
        d.rectangle((55, 715, 235, 895), fill=(55, 60, 70, 255), outline=(30, 35, 45, 255), width=7)
        d.rectangle((72, 735, 218, 820), fill=(25, 30, 38, 255))
        d.rectangle((255, 715, 465, 895), fill=(205, 215, 220, 255), outline=(95, 105, 110, 255), width=7)
        d.rectangle((275, 735, 445, 875), fill=(75, 115, 145, 255))
        d.rectangle((520, 700, 680, 895), fill=(185, 205, 210, 255), outline=(95, 105, 110, 255), width=7)
        d.line((535, 795, 665, 795), fill=(95, 105, 110, 255), width=5)
    elif kind == "gym":
        d.rectangle((35, 180, 685, 590), fill=(42, 55, 70, 255), outline=(25, 30, 40, 255), width=10)
        d.rectangle((50, 195, 670, 575), fill=(95, 135, 155, 100))
        d.line((360, 195, 360, 575), fill=(210, 220, 225, 90), width=5)
        d.rectangle((70, 775, 650, 825), fill=(35, 40, 50, 255))
        d.rectangle((110, 825, 145, 900), fill=(35, 40, 50, 255))
        d.rectangle((575, 825, 610, 900), fill=(35, 40, 50, 255))
        for x in (145, 575):
            d.rectangle((x - 12, 620, x + 12, 835), fill=(35, 35, 45, 255))
            d.ellipse((x - 55, 600, x - 10, 690), fill=(35, 35, 45, 255))
            d.ellipse((x + 10, 600, x + 55, 690), fill=(35, 35, 45, 255))
        d.rectangle((265, 845, 455, 875), fill=(55, 60, 70, 255))
    elif kind == "school":
        d.rectangle((35, 180, 270, 470), fill=(85, 150, 195, 255), outline=(45, 55, 70, 255), width=9)
        d.line((152, 185, 152, 465), fill=(225, 235, 240, 255), width=6)
        d.rectangle((330, 180, 690, 500), fill=(35, 85, 65, 255), outline=(70, 55, 40, 255), width=10)
        d.line((370, 275, 625, 275), fill=(235, 235, 215, 200), width=5)
        d.line((390, 335, 570, 335), fill=(235, 235, 215, 200), width=5)
        d.rectangle((125, 650, 600, 690), fill=(110, 70, 45, 255))
        d.rectangle((155, 690, 185, 880), fill=(85, 55, 38, 255))
        d.rectangle((540, 690, 570, 880), fill=(85, 55, 38, 255))
        for x, col in ((210, (220, 75, 65, 255)), (255, (65, 130, 210, 255)), (300, (235, 185, 55, 255))):
            d.rectangle((x, 615, x + 36, 650), fill=col)
    else:
        for x, h in ((35, 430), (170, 520), (520, 475), (650, 390)):
            d.rectangle((x - 8, 700, x + 8, 875), fill=(100, 65, 35, 255))
            d.polygon([(x, 850 - h), (x - 75, 760), (x + 75, 760)], fill=(20, 115, 70, 255), outline=(15, 65, 45, 255))
        if kind == "street":
            d.rectangle((0, 825, FW, 900), fill=(105, 110, 118, 255))
            d.line((0, 862, FW, 862), fill=(240, 220, 120, 230), width=5)
            for x in (100, 600):
                d.rectangle((x, 400, x + 95, 820), fill=(170, 125, 90, 255), outline=(80, 65, 55, 255), width=6)
                d.rectangle((x + 12, 425, x + 83, 535), fill=(105, 175, 210, 255))
                d.rectangle((x + 12, 565, x + 83, 675), fill=(105, 175, 210, 255))
        else:
            d.ellipse((65, 770, 155, 810), fill=(245, 220, 95, 255))
    return bg

def _scene_actors(scene_idx, scene, dialogue_turns):
    from rig import make_spec
    action = scene.get("action") or ["walk","point","surprised","run","laugh"][scene_idx % 5]
    mood = scene.get("mood") or ("surprised" if action=="surprised" else "happy")
    actors = [{
        "spec": make_spec("blue","blue"), "action": action,
        "x0": float(scene.get("x",0.28)),
        "x1": float(scene.get("x_end",0.38 if action in ("walk","run","sneak") else scene.get("x",0.28))),
        "facing": 1, "mood": mood, "talk_intervals": []
    }]
    has_second = any(turn.get("speaker") == "green" for turn in dialogue_turns) or scene.get("cast") == "double"
    if has_second:
        actors.append({
            "spec": make_spec("green","green"), "action": scene.get("actor2_action","idle"),
            "x0": float(scene.get("actor2_x",0.72)), "x1": float(scene.get("actor2_x",0.72)),
            "facing": -1, "mood": scene.get("actor2_mood","happy"),
            "talk_intervals": []
        })
    return actors

async def build_rig_video(storyboard, output_mp4):
    """Render every scene with the procedural stickman rig and a drawn cartoon set."""
    from rig import FW, FH, render_scene
    tmp_dir = tempfile.mkdtemp(prefix="stickman_rig_")
    segments = []
    try:
        for idx, scene in enumerate(storyboard["scenes"]):
            print(f"  Rig scene {idx + 1}/{len(storyboard['scenes'])}")
            audio = os.path.join(tmp_dir, f"audio_{idx}.mp3")
            segment = os.path.join(tmp_dir, f"scene_{idx}.mp4")
            turns = scene.get("dialogues") or [{"speaker":"blue","text":scene.get("dialogue") or scene.get("narration","")}]
            turns = [t for t in turns if (t.get("text") or "").strip()]
            if not turns:
                raise RuntimeError(f"Scene {idx+1} has no spoken dialogue")
            turn_files, intervals = [], []
            cursor = 0.0
            for turn_no, turn in enumerate(turns):
                voice = SECOND_VOICE if turn.get("speaker") == "green" else VOICE
                turn_file = os.path.join(tmp_dir, f"audio_{idx}_{turn_no}.mp3")
                turn_duration = await synthesize_scene_audio(turn["text"], turn_file, voice)
                turn_files.append(turn_file)
                intervals.append((turn.get("speaker","blue"), cursor, cursor + turn_duration))
                cursor += turn_duration + 0.12
            concat_list = os.path.join(tmp_dir, f"audio_{idx}.txt")
            with open(concat_list, "w", encoding="utf-8") as af:
                for path in turn_files:
                    af.write("file '" + path.replace("\\","/").replace("'","'\\''") + "'\n")
            joined = subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",concat_list,"-c:a","libmp3lame","-q:a","4",audio],
                                    stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
            if joined.returncode != 0:
                raise RuntimeError(f"Dialogue audio join failed: {(joined.stderr or '')[-2000:]}")
            audio_duration = get_audio_duration(audio)
            duration = max(2.5, audio_duration + 0.35)
            mouth_curves = extract_cartoon_lipsync_curves(audio, tmp_dir)
            bg = make_cartoon_background(scene, idx)
            actors = _scene_actors(idx, scene, turns)
            for actor in actors:
                speaker = "green" if actor["spec"]["shirt"] == (67, 160, 71) else "blue"
                spans = [(begin, finish) for who, begin, finish in intervals if who == speaker]
                actor["talk_intervals"] = spans
                actor["mouth_curves"] = mouth_curves
            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}",
                "-r", str(FPS), "-i", "pipe:0",
                "-i", audio,
                "-vf", "scale=1080:1920,format=yuv420p",
                "-map", "0:v", "-map", "1:a", "-t", f"{duration:.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-c:a", "aac", "-b:a", "160k", "-shortest", segment
            ]
            # Render frames to a temporary raw-video file first. Streaming frames
            # through stdin can raise BrokenPipeError if FFmpeg exits early; using
            # a file lets FFmpeg report its real error and avoids pipe deadlocks.
            raw_video = os.path.join(tmp_dir, f"scene_{idx}.rgb")
            with open(raw_video, "wb") as raw_out:
                render_scene(bg, actors, 0.64, duration, FPS, raw_out.write)

            cmd[cmd.index("pipe:0")] = raw_video
            result = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg scene {idx+1} failed (exit {result.returncode}): "
                    f"{(result.stderr or '')[-5000:]}"
                )
            try:
                os.remove(raw_video)
            except OSError:
                pass
            segments.append(segment)

        concat = os.path.join(tmp_dir, "concat.txt")
        with open(concat, "w", encoding="utf-8") as f:
            for path in segments:
                f.write("file '" + path.replace("\\", "/").replace("'", "'\\''") + "'\n")
        subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",concat,"-c","copy",output_mp4], check=True)
        print(f"Cartoon test video ready: {output_mp4}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# --- 4. ASSEMBLE VIDEO WITH SUBTITLES ---
async def build_video(storyboard, output_mp4):
    if os.environ.get('MOTION', 'rig').strip().lower() == 'rig':
        return await build_rig_video(storyboard, output_mp4)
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

    print("2. Building Urdu Stickman cartoon with character dialogue (no captions or background music)...")
    await build_video(storyboard, OUTPUT_MP4)

    if ENABLE_YOUTUBE_UPLOAD and os.environ.get("ALLOW_YOUTUBE_UPLOAD", "false").strip().lower() == "true":
        print("3. Uploading to YouTube...")
        upload_to_youtube(OUTPUT_MP4, storyboard)
    else:
        print("3. Skipping YouTube upload (ENABLE_YOUTUBE_UPLOAD=false). Test video ready.")


if __name__ == "__main__":
    asyncio.run(main())
