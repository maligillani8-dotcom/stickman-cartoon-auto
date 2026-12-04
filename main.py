import os
import json
import math
import time
import asyncio
import subprocess
import tempfile
import shutil
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
import edge_tts
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- CONFIGURATION ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
YT_CLIENT_ID = os.environ.get("YT_CLIENT_ID")
YT_CLIENT_SECRET = os.environ.get("YT_CLIENT_SECRET")
YT_REFRESH_TOKEN = os.environ.get("YT_REFRESH_TOKEN")

# Jab sirf test karna ho to False rakhein; live upload ke liye True kar dein
ENABLE_YOUTUBE_UPLOAD = False
PRIVACY_STATUS = "private"  # "private" | "unlisted" | "public"

WIDTH, HEIGHT = 1080, 1920  # YouTube Shorts (9:16)
FPS = 30
VOICE = "en-US-AndrewNeural"
HISTORY_FILE = "history.json"
OUTPUT_MP4 = "final_stickman_short.mp4"
STORYBOARD_JSON = "storyboard_test.json"


# --- 1. GENERATE STORYBOARD VIA GEMINI ---
def generate_storyboard():
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    past_topics = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            past_topics = json.load(f)

    prompt = f"""
    Create a viral, punchy 35-45 second Stickman Animation YouTube Short script about human psychology, money habits, or clever life lessons.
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
          "pose": "idle | pointing | thinking | celebrating | shocked",
          "emotion": "neutral | happy | angry | shocked",
          "badge_text": "2-3 WORD KEY PHRASE"
        }}
      ]
    }}
    Include 5 to 7 scenes total. Keep each narration clear, energetic, and easy to speak aloud.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise RuntimeError("Gemini returned an empty response.")

    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from Gemini: {raw_text[:400]}") from exc

    if not isinstance(data, dict) or "topic" not in data or "scenes" not in data:
        raise RuntimeError(f"Unexpected storyboard structure: {data}")

    past_topics.append(data["topic"])
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(past_topics, f, indent=2)

    return data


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


# --- 3. STICKMAN PROCEDURAL FRAME RENDERER ---
def load_font(size):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arialbd.ttf"
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_BADGE = load_font(56)
FONT_SUB = load_font(44)
FONT_PROP = load_font(54)


def fit_text_lines(draw, text, font, max_width, max_lines=3):
    words = text.split()
    lines, current = [], ""
    for w in words:
        test = f"{current} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)

    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".") + "..."
    return lines


def draw_centered_lines(draw, lines, font, center_x, start_y, fill=(20, 20, 20), gap=12):
    y = start_y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        draw.text((center_x - w // 2, y), line, font=font, fill=fill)
        y += h + gap


def draw_scene_props(draw, pose, emotion, t):
    pulse = math.sin(t * 7)

    if pose == "thinking":
        # Floating lightbulb / question mark above right side
        bx = 780
        by = 640 + int(pulse * 18)
        draw.ellipse([bx - 55, by - 55, bx + 55, by + 55], fill=(255, 232, 102), outline=(25, 28, 36), width=6)
        draw.text((bx - 16, by - 32), "?", font=FONT_PROP, fill=(25, 28, 36))

    elif pose == "celebrating":
        # Animated sparkles around the stickman
        sparkles = [
            (250, 660, int(pulse * 12)),
            (830, 640, int(-pulse * 12)),
            (290, 960, int(-pulse * 10)),
            (790, 950, int(pulse * 10)),
        ]
        for sx, sy, dy in sparkles:
            y_pos = sy + dy
            draw.line([(sx - 24, y_pos), (sx + 24, y_pos)], fill=(255, 175, 0), width=7)
            draw.line([(sx, y_pos - 24), (sx, y_pos + 24)], fill=(255, 175, 0), width=7)

    elif pose == "pointing":
        # Forward arrow showing momentum / direction
        ax = 790 + int(pulse * 22)
        ay = 960
        draw.line([(ax - 70, ay), (ax + 40, ay)], fill=(230, 65, 50), width=12)
        draw.polygon([(ax + 40, ay - 26), (ax + 85, ay), (ax + 40, ay + 26)], fill=(230, 65, 50))

    elif pose == "shocked" or emotion == "shocked":
        # Alert exclamation badge on left
        ex = 260
        ey = 680 + int(math.sin(t * 14) * 14)
        draw.polygon([(ex, ey - 58), (ex - 54, ey + 42), (ex + 54, ey + 42)], fill=(255, 90, 75), outline=(25, 28, 36), width=5)
        draw.text((ex - 10, ey - 24), "!", font=FONT_PROP, fill=(255, 255, 255))


def render_stickman_frame(frame_idx, scene):
    img = Image.new("RGB", (WIDTH, HEIGHT), (248, 249, 252))
    draw = ImageDraw.Draw(img)

    t = frame_idx / FPS

    # Scrolling subtle grid to create real forward motion sense
    grid_step = 90
    scroll_x = int((t * 120) % grid_step)
    for gx in range(-scroll_x, WIDTH + grid_step, grid_step):
        draw.line([(gx, 0), (gx, HEIGHT)], fill=(235, 238, 245), width=2)
    for gy in range(0, HEIGHT + grid_step, grid_step):
        draw.line([(0, gy), (WIDTH, gy)], fill=(235, 238, 245), width=2)

    # Top Keyword Badge Card
    badge = scene.get("badge_text", "").upper().strip()
    if badge:
        badge_lines = fit_text_lines(draw, badge, FONT_BADGE, WIDTH - 340, max_lines=2)
        draw.rounded_rectangle([130, 230, WIDTH - 130, 385], radius=30, fill=(255, 224, 71), outline=(20, 20, 20), width=6)
        draw_centered_lines(draw, badge_lines, FONT_BADGE, WIDTH // 2, 255, fill=(20, 20, 20), gap=8)

    # Ground line
    ground_y = 1280
    draw.line([(100, ground_y), (WIDTH - 100, ground_y)], fill=(40, 40, 40), width=8)

    # Active walking & body motion
    stride = math.sin(t * 9)
    lift_l = max(0.0, math.cos(t * 9))
    lift_r = max(0.0, -math.cos(t * 9))
    bob = int(abs(stride) * 18)
    lean = int(stride * 12)

    cx = WIDTH // 2 + int(math.sin(t * 2.5) * 35)
    hip_y = ground_y - 235 - bob
    neck_y = hip_y - 225
    head_r = 92
    head_cy = neck_y - head_r + int(math.sin(t * 7) * 8)
    stroke = 16
    ink = (25, 28, 36)

    # Scene props behind/around character
    pose = scene.get("pose", "idle")
    emotion = scene.get("emotion", "neutral")
    draw_scene_props(draw, pose, emotion, t)

    # Animated walking legs
    foot_lx = cx + int(stride * 105)
    foot_ly = ground_y - int(lift_l * 55)
    foot_rx = cx - int(stride * 105)
    foot_ry = ground_y - int(lift_r * 55)

    draw.line([(cx, hip_y), (foot_lx, foot_ly)], fill=ink, width=stroke)
    draw.line([(cx, hip_y), (foot_rx, foot_ry)], fill=ink, width=stroke)

    # Torso with slight lean
    top_x = cx + lean
    draw.line([(top_x, neck_y), (cx, hip_y)], fill=ink, width=stroke)

    # Arms based on Pose + dynamic swing
    shoulder_y = neck_y + 42
    swing = int(stride * 45)
    wave = int(math.sin(t * 12) * 24)

    if pose == "pointing":
        draw.line([(top_x, shoulder_y), (top_x - 100 - swing, shoulder_y + 115)], fill=ink, width=stroke)
        draw.line([(top_x, shoulder_y), (top_x + 205, shoulder_y - 45 + wave)], fill=ink, width=stroke)
    elif pose == "thinking":
        draw.line([(top_x, shoulder_y), (top_x - 95, shoulder_y + 125 - swing // 2)], fill=ink, width=stroke)
        draw.line([(top_x, shoulder_y), (top_x + 110, shoulder_y + 35), (top_x + 52, head_cy + 72)], fill=ink, width=stroke)
    elif pose == "celebrating":
        draw.line([(top_x, shoulder_y), (top_x - 155, shoulder_y - 145 + wave)], fill=ink, width=stroke)
        draw.line([(top_x, shoulder_y), (top_x + 155, shoulder_y - 145 - wave)], fill=ink, width=stroke)
    elif pose == "shocked":
        draw.line([(top_x, shoulder_y), (top_x - 140, head_cy + 5 + wave // 2)], fill=ink, width=stroke)
        draw.line([(top_x, shoulder_y), (top_x + 140, head_cy + 5 - wave // 2)], fill=ink, width=stroke)
    else:
        draw.line([(top_x, shoulder_y), (top_x - 115 - swing, shoulder_y + 95)], fill=ink, width=stroke)
        draw.line([(top_x, shoulder_y), (top_x + 115 + swing, shoulder_y + 95)], fill=ink, width=stroke)

    # Head Circle
    draw.ellipse(
        [top_x - head_r, head_cy - head_r, top_x + head_r, head_cy + head_r],
        fill=(255, 255, 255), outline=ink, width=stroke
    )

    # Eyes (blink every ~3 seconds)
    is_blinking = (frame_idx % 90) in (0, 1, 2)
    eye_y = head_cy - 15
    if is_blinking:
        draw.line([(top_x - 45, eye_y), (top_x - 20, eye_y)], fill=ink, width=8)
        draw.line([(top_x + 20, eye_y), (top_x + 45, eye_y)], fill=ink, width=8)
    else:
        draw.ellipse([top_x - 42, eye_y - 10, top_x - 22, eye_y + 10], fill=ink)
        draw.ellipse([top_x + 22, eye_y - 10, top_x + 42, eye_y + 10], fill=ink)

    # Eyebrows based on emotion
    if emotion == "angry":
        draw.line([(top_x - 50, eye_y - 28), (top_x - 18, eye_y - 16)], fill=ink, width=7)
        draw.line([(top_x + 50, eye_y - 28), (top_x + 18, eye_y - 16)], fill=ink, width=7)
    elif emotion == "shocked":
        draw.arc([top_x - 50, eye_y - 36, top_x - 16, eye_y - 16], 180, 360, fill=ink, width=6)
        draw.arc([top_x + 16, eye_y - 36, top_x + 50, eye_y - 16], 180, 360, fill=ink, width=6)

    # Talking Mouth (lip-sync oscillation)
    mouth_y = head_cy + 35
    talk_open = abs(math.sin(t * 18)) > 0.42
    if emotion == "shocked":
        draw.ellipse([top_x - 18, mouth_y - 18, top_x + 18, mouth_y + 22], outline=ink, width=8)
    elif talk_open:
        draw.ellipse([top_x - 26, mouth_y - 12, top_x + 26, mouth_y + 18], fill=ink)
    else:
        draw.arc([top_x - 28, mouth_y - 10, top_x + 28, mouth_y + 15], 0, 180, fill=ink, width=8)

    # Subtitle Box at Bottom (fitted cleanly inside box)
    sub_lines = fit_text_lines(draw, scene["narration"], FONT_SUB, WIDTH - 240, max_lines=3)
    draw.rounded_rectangle([80, 1380, WIDTH - 80, 1660], radius=28, fill=(255, 255, 255), outline=(210, 215, 225), width=4)
    draw_centered_lines(draw, sub_lines, FONT_SUB, WIDTH // 2, 1418, fill=(30, 35, 45), gap=14)

    return img


# --- 4. ASSEMBLE FULL VIDEO ---
async def build_video(storyboard, output_mp4):
    tmp_dir = tempfile.mkdtemp()
    segment_files = []

    try:
        for idx, scene in enumerate(storyboard["scenes"]):
            print(f"  Scene {idx + 1}/{len(storyboard['scenes'])}: synthesizing audio...")
            audio_path = os.path.join(tmp_dir, f"scene_{idx}.mp3")
            audio_dur = await synthesize_scene_audio(scene["narration"], audio_path)
            duration = audio_dur + 0.25

            frames_dir = os.path.join(tmp_dir, f"frames_{idx}")
            os.makedirs(frames_dir, exist_ok=True)
            total_frames = max(1, int(duration * FPS))

            for f_i in range(total_frames):
                frame_img = render_stickman_frame(f_i, scene)
                frame_img.save(os.path.join(frames_dir, f"frame_{f_i:05d}.png"))

            seg_mp4 = os.path.join(tmp_dir, f"seg_{idx}.mp4")
            subprocess.run([
                "ffmpeg", "-y", "-framerate", str(FPS),
                "-i", os.path.join(frames_dir, "frame_%05d.png"),
                "-i", audio_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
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
        token_uri="[https://oauth2.googleapis.com/token](https://oauth2.googleapis.com/token)",
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
        scopes=["[https://www.googleapis.com/auth/youtube.upload](https://www.googleapis.com/auth/youtube.upload)"]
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
    print("1. Generating stickman storyboard...")
    storyboard = generate_storyboard()
    print(f"Topic: {storyboard['topic']}")
    with open(STORYBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    print("2. Rendering stickman animation & audio...")
    await build_video(storyboard, OUTPUT_MP4)

    if ENABLE_YOUTUBE_UPLOAD:
        print("3. Uploading to YouTube...")
        upload_to_youtube(OUTPUT_MP4, storyboard)
    else:
        print("3. Skipping YouTube upload (ENABLE_YOUTUBE_UPLOAD=False). Test video ready.")


if __name__ == "__main__":
    asyncio.run(main())
