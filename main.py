import os
import sys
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


# Force UTF-8 console output so Urdu text cannot crash Windows/Actions logs.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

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

    # Prefer an exact scene asset, then a file named for the scene's background.
    # Do not silently reuse one unrelated image for every scene.
    if not chosen:
        background_key = (scene.get("background") or "").strip().lower()
        if background_key:
            chosen = next(
                (path for path in flow_files
                 if background_key in os.path.splitext(os.path.basename(path))[0].lower()),
                None,
            )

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
    """Create a polished, dimensional cartoon environment with perspective and detailed props."""
    from rig import FW, FH
    kind = (scene.get("background") or "park").lower()
    bg = Image.new("RGB", (FW, FH), (205, 218, 228))
    d = ImageDraw.Draw(bg, "RGB")

    def gradient(top, bottom, y0, y1):
        for yy in range(y0, y1):
            q = (yy-y0) / max(1, y1-y0)
            col = tuple(int(top[i]*(1-q)+bottom[i]*q) for i in range(3))
            d.line((0, yy, FW, yy), fill=col)

    def rounded(box, fill, outline=(70, 65, 60), width=3, radius=12):
        d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

    # Main room: soft light, wall panels, skirting and a perspective floor.
    wall_top = (180, 211, 226) if kind == "supermarket" else (205, 215, 220)
    wall_bottom = (232, 230, 216) if kind == "supermarket" else (226, 220, 207)
    gradient(wall_top, wall_bottom, 0, 900)
    d.polygon([(0,900),(FW,900),(FW,FH),(0,FH)], fill=(160,145,126))
    d.rectangle((0, 875, FW, 910), fill=(111, 94, 77))
    d.line((0, 875, FW, 875), fill=(245, 235, 218), width=7)
    # Floorboards/perspective lines converge to a vanishing point.
    for x in range(-500, FW+600, 115):
        d.line((FW//2, 875, x, FH), fill=(194,177,154), width=3)
    for yy in (960, 1080, 1220, 1390):
        d.line((0, yy, FW, yy), fill=(135,119,101), width=2)
    # Ceiling lights and soft pools of light.
    for x in (120, 360, 600):
        rounded((x-54, 42, x+54, 65), (255,250,225), (210,205,185), 2, 10)
        d.ellipse((x-72, 58, x+72, 135), fill=(245,240,213))
    if kind == "supermarket":
        # Deep aisle perspective: rear wall, illuminated sign and two shelf banks.
        d.rectangle((0, 145, FW, 205), fill=(164, 188, 198))
        rounded((125, 112, 595, 205), (181, 35, 43), (105, 25, 31), 7, 18)
        d.text((FW//2, 157), "SUPERMARKET", anchor="mm", fill=(255,255,245), stroke_width=2, stroke_fill=(95,20,24))
        # Back aisle shelf units with depth and metal uprights.
        for x0, x1 in ((18, 315), (405, 702)):
            d.polygon([(x0,300),(x1,300),(x1-22,825),(x0+22,825)], fill=(92,75,63))
            d.polygon([(x0+12,315),(x1-12,315),(x1-32,805),(x0+32,805)], fill=(226,218,202))
            for level, yy in enumerate((420,555,690,805)):
                left = x0 + 18 + level*4
                right = x1 - 18 - level*4
                d.polygon([(left,yy),(right,yy),(right-12,yy+19),(left+12,yy+19)], fill=(104,79,58))
                d.line((left,yy,right,yy), fill=(242,225,196), width=7)
                # Individually shaded packs, jars and cartons.
                count = 7
                span = (right-left-22)//count
                palette = [(195,55,49),(235,166,45),(52,125,174),(68,145,83),(235,225,201),(142,83,153)]
                for j in range(count):
                    xx = left+12+j*span
                    ww = max(18, span-7)
                    hh = 52 + ((j*17+level*11+scene_idx*3)%32)
                    col = palette[(j+level+scene_idx)%len(palette)]
                    rounded((xx, yy-hh, xx+ww, yy-5), col, (75,65,58), 2, 5)
                    d.rectangle((xx+4, yy-hh+9, xx+ww-4, yy-hh+15), fill=(250,242,220))
                    d.line((xx+ww//2, yy-hh+20, xx+ww//2, yy-12), fill=tuple(max(0,c-25) for c in col), width=2)
        # Aisle end-cap, checkout counter and trolley in foreground.
        rounded((475, 760, 695, 930), (117,75,48), (67,48,35), 6, 15)
        d.polygon([(475,760),(505,735),(715,735),(695,760)], fill=(164,116,76))
        rounded((495,785,675,855), (228,225,210), (80,70,60), 3, 8)
        d.rectangle((520,805,650,840), fill=(72,125,135))
        # Shopping trolley silhouette at right foreground.
        d.line((535,940,665,940,635,1065,565,1065), fill=(65,72,77), width=9)
        d.line((535,940,510,905), fill=(65,72,77), width=8)
        d.line((545,950,655,950,632,1038,563,1038), fill=(120,140,145), width=5)
        for wx in (565,645):
            d.ellipse((wx-13,1060,wx+13,1086), fill=(45,48,52))
    elif kind == "office":
        rounded((35,210,310,520),(75,139,177),(50,65,75),12,12)
        d.line((172,215,172,515),fill=(225,235,235),width=8)
        d.line((40,365,305,365),fill=(225,235,235),width=8)
        rounded((430,250,680,800),(116,82,59),(65,48,38),8,10)
        rounded((80,680,490,725),(125,82,52),(70,48,35),5,8)
        rounded((210,440,405,610),(32,43,56),(15,22,30),8,12)
        d.rectangle((226,456,389,590),fill=(103,171,196))
    elif kind == "bedroom":
        rounded((35,190,290,510),(62,87,133),(35,48,80),10,12)
        d.line((162,195,162,505),fill=(220,230,235),width=7)
        rounded((90,650,675,930),(100,65,125),(45,30,75),10,18)
        rounded((115,610,365,760),(238,228,207),(170,155,135),5,22)
    elif kind == "kitchen":
        for x in (20,185,350,515):
            rounded((x,245,x+150,500),(226,230,222),(135,145,140),6,8)
            d.line((x+75,252,x+75,493),fill=(175,183,176),width=4)
            d.ellipse((x+58,365,x+69,376),fill=(80,85,88))
        d.rectangle((0,620,FW,685),fill=(105,75,55))
        d.rectangle((0,685,FW,720),fill=(215,220,218))
        rounded((45,730,245,930),(65,70,78),(35,38,45),8,12)
        rounded((275,730,470,930),(190,207,211),(100,115,120),8,12)
    elif kind == "gym":
        rounded((35,190,685,590),(52,67,82),(28,35,45),10,12)
        d.rectangle((50,205,670,575),fill=(110,145,160))
        d.line((360,205,360,575),fill=(220,230,230),width=5)
        for x in (145,575):
            d.rectangle((x-10,630,x+10,865),fill=(45,48,53))
            for yy in (635,790):
                d.ellipse((x-54,yy-25,x-12,yy+65),fill=(42,45,50))
                d.ellipse((x+12,yy-25,x+54,yy+65),fill=(42,45,50))
    elif kind == "school":
        rounded((35,190,280,500),(83,151,194),(45,65,80),10,10)
        rounded((330,185,690,520),(38,90,67),(65,55,40),10,8)
        for yy in (290,365):
            d.line((375,yy,635,yy),fill=(235,232,208),width=5)
        rounded((105,670,615,720),(123,83,54),(70,48,32),5,7)
    else:
        # Outdoor environment with layered hills, trees, path and clouds.
        gradient((105,183,224),(220,231,221),0,900)
        for cx,cy,rx in ((110,160,70),(360,115,90),(610,190,75)):
            d.ellipse((cx-rx,cy-28,cx+rx,cy+28),fill=(250,250,242))
        d.polygon([(0,760),(145,475),(300,760),(470,445),(720,760)],fill=(93,137,143))
        d.polygon([(0,830),(180,650),(360,840),(560,630),(720,820)],fill=(68,128,91))
        d.rectangle((0,850,FW,FH),fill=(83,151,82))
        for x in (65,170,545,655):
            d.rectangle((x-9,590,x+9,890),fill=(104,70,43))
            for ox,oy,r in ((0,0,76),(-38,-35,55),(40,-32,55)):
                d.ellipse((x+ox-r,590+oy-r,x+ox+r,590+oy+r),fill=(42,119,69))
        if kind == "street":
            d.rectangle((0,850,FW,FH),fill=(82,91,101))
            d.line((0,1010,FW,1010),fill=(245,220,125),width=7)
            for x in (35,565):
                rounded((x,365,x+130,850),(178,137,100),(95,72,55),7,8)
                for yy in (420,565,710):
                    rounded((x+17,yy,x+110,yy+88),(105,174,204),(65,90,105),4,5)
    # Gentle vignette-like frame and warm bounce highlights.
    d.line((5,5,FW-5,5),fill=(255,255,255),width=8)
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
    flow_files = _list_flow_assets(FLOW_DIR)
    print(f"  Background assets found in '{FLOW_DIR}': {len(flow_files)}")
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
            asset_kind, asset_path = resolve_scene_asset(scene, idx, tmp_dir, flow_files)
            if asset_kind == "image":
                with Image.open(asset_path) as source_bg:
                    # Fit the supplied Google Flow artwork to the vertical scene canvas.
                    from PIL import ImageOps
                    bg = ImageOps.fit(
                        source_bg.convert("RGB"), (rig.FW, rig.FH),
                        method=Image.Resampling.LANCZOS,
                    )
                print(f"    Scene {idx + 1}: using supplied visual background")
            elif asset_kind == "video":
                still_path = os.path.join(tmp_dir, f"bg_video_{idx}.png")
                extract = subprocess.run(
                    ["ffmpeg", "-y", "-ss", "0.5", "-i", asset_path,
                     "-frames:v", "1", still_path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                )
                if extract.returncode != 0 or not os.path.isfile(still_path):
                    raise RuntimeError(f"Could not extract background frame: {(extract.stderr or '')[-1200:]}")
                with Image.open(still_path) as source_bg:
                    from PIL import ImageOps
                    bg = ImageOps.fit(
                        source_bg.convert("RGB"), (rig.FW, rig.FH),
                        method=Image.Resampling.LANCZOS,
                    )
                print(f"    Scene {idx + 1}: using frame from supplied background clip")
            else:
                bg = make_cartoon_background(scene, idx)
                print(f"    Scene {idx + 1}: no matching Flow background; using procedural fallback")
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
