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
IMAGE_GEN_MODEL = "gemini-2.5-flash-image"
IMAGEN_FALLBACK_MODEL = "imagen-3.0-generate-002"
HISTORY_FILE = "history.json"
OUTPUT_MP4 = "final_stickman_short.mp4"
STORYBOARD_JSON = "storyboard_test.json"

STYLE_ANCHOR = (
    "2D illustrated comic cartoon style in 9:16 vertical aspect ratio, round white cartoon heads "
    "with expressive eyes, eyebrows, and mouths, thin black stick limbs, colored t-shirts, "
    "rich atmospheric background with lighting, funny or ironic visual storytelling, crisp outlines, "
    "no watermarks, no random text boxes."
)


# --- 1. GENERATE STORYBOARD + SCENE IMAGE PROMPTS VIA GEMINI ---
def generate_storyboard():
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    past_topics = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            past_topics = json.load(f)

    prompt = f"""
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


# --- 3. GENERATE SCENE ILLUSTRATION (GEMINI IMAGE + IMAGEN + PILLOW FALLBACK) ---
def _fallback_scene_image(scene_text, out_png):
    img = Image.new("RGB", (WIDTH, HEIGHT), (28, 34, 54))
    draw = ImageDraw.Draw(img)
    cx = WIDTH // 2
    ground_y = 1350
    draw.line([(120, ground_y), (WIDTH - 120, ground_y)], fill=(230, 235, 245), width=8)
    draw.line([(cx, ground_y - 240), (cx - 80, ground_y)], fill=(20, 20, 20), width=14)
    draw.line([(cx, ground_y - 240), (cx + 80, ground_y)], fill=(20, 20, 20), width=14)
    draw.rounded_rectangle([cx - 95, ground_y - 430, cx + 95, ground_y - 230], radius=24, fill=(255, 196, 36), outline=(20, 20, 20), width=8)
    draw.ellipse([cx - 95, ground_y - 625, cx + 95, ground_y - 435], fill=(255, 255, 255), outline=(20, 20, 20), width=12)
    draw.ellipse([cx - 42, ground_y - 545, cx - 18, ground_y - 521], fill=(20, 20, 20))
    draw.ellipse([cx + 18, ground_y - 545, cx + 42, ground_y - 521], fill=(20, 20, 20))
    draw.arc([cx - 35, ground_y - 505, cx + 35, ground_y - 465], 0, 180, fill=(20, 20, 20), width=8)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        font = ImageFont.load_default()

    words = scene_text.split()
    lines, current = [], ""
    for w in words:
        test = f"{current} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= WIDTH - 200:
            current = test
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)

    y = 1440
    for line in lines[:3]:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        draw.text(((WIDTH - w) // 2, y), line, font=font, fill=(255, 255, 255))
        y += 54

    img.save(out_png)


def _save_resized_image(raw_bytes, out_png):
    with open(out_png, "wb") as f:
        f.write(raw_bytes)
    img = Image.open(out_png).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    img.save(out_png)


def generate_scene_image(scene, out_png):
    client = genai.Client(api_key=GEMINI_API_KEY)
    scene_desc = scene.get("image_prompt") or scene.get("narration", "")
    full_prompt = f"{STYLE_ANCHOR} Scene action: {scene_desc}"

    # 1) Primary: generate_content with image model
    try:
        resp = client.models.generate_content(
            model=IMAGE_GEN_MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
            ),
        )
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in (getattr(content, "parts", None) or []):
                inline_data = getattr(part, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    _save_resized_image(inline_data.data, out_png)
                    print(f"    Scene image ready via {IMAGE_GEN_MODEL}")
                    return
    except Exception as exc:
        print(f"    [{IMAGE_GEN_MODEL} fallback] {repr(exc)}")

    # 2) Secondary: Imagen model fallback
    try:
        result = client.models.generate_images(
            model=IMAGEN_FALLBACK_MODEL,
            prompt=full_prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                output_mime_type="image/png",
                aspect_ratio="9:16",
            ),
        )
        generated = getattr(result, "generated_images", None) or []
        if generated and getattr(generated[0], "image", None):
            img_bytes = getattr(generated[0].image, "image_bytes", None)
            if img_bytes:
                _save_resized_image(img_bytes, out_png)
                print(f"    Scene image ready via {IMAGEN_FALLBACK_MODEL}")
                return
    except Exception as exc:
        print(f"    [{IMAGEN_FALLBACK_MODEL} fallback] {repr(exc)}")

    _fallback_scene_image(scene_desc, out_png)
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

            generate_scene_image(scene, img_path)

            # Subtle dynamic zoom/pan motion per scene + audio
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
