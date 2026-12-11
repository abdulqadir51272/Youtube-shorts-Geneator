"""
AI Shorts Generator  (Streamlit + Groq)
---------------------------------------
Paste a video link (YouTube or any site supported by yt-dlp) or upload a file.
Groq's Whisper transcribes the audio, a Groq LLM picks the most engaging
moments and writes a title / hook / caption / hashtags for each one, and
ffmpeg cuts them into vertical clips (with optional burned-in captions).

Run with:   streamlit run app.py
Get a free Groq API key at https://console.groq.com/keys
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import streamlit as st
import yt_dlp

try:
    from groq import Groq
except ImportError:  # handled in the UI
    Groq = None

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

PRESETS = {
    "YouTube Shorts / Reels / TikTok (9:16)": (1080, 1920),
    "Instagram Portrait Post (4:5)": (1080, 1350),
    "Square (1:1)": (1080, 1080),
    "Landscape (16:9)": (1920, 1080),
}

WHISPER_MODELS = ["whisper-large-v3-turbo", "whisper-large-v3"]
LLM_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]

MODE_AI = "🤖 AI viral moments (Groq)"
MODE_LOUD = "🔊 Loudest moments (no AI)"
MODE_EVEN = "✂️ Split evenly from the start"
MODE_CUSTOM = "⏱️ Custom time range"

WORK_ROOT = Path(tempfile.gettempdir()) / "shorts_generator"
WORK_ROOT.mkdir(parents=True, exist_ok=True)


def ffmpeg_exe() -> str:
    """Use system ffmpeg if available, otherwise the bundled binary."""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #

def parse_time(text: str) -> float:
    """Parse 'ss', 'mm:ss' or 'hh:mm:ss' into seconds."""
    seconds = 0.0
    for p in text.strip().split(":"):
        seconds = seconds * 60 + float(p)
    return seconds


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def get_duration(path: Path) -> float:
    """Read duration by parsing `ffmpeg -i` output (no ffprobe needed)."""
    proc = subprocess.run([ffmpeg_exe(), "-i", str(path)],
                          stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError("Could not read the video duration.")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #

class YouTubeBlocked(RuntimeError):
    """Raised when YouTube asks for a sign-in / bot check."""


def server_cookies() -> Path | None:
    """
    Optional: the app OWNER can put a cookies.txt next to app.py (or set the
    YT_COOKIES_FILE env var) so that visitors never need their own account.
    """
    candidates = []
    if os.environ.get("YT_COOKIES_FILE"):
        candidates.append(Path(os.environ["YT_COOKIES_FILE"]))
    candidates.append(Path(__file__).parent / "cookies.txt")
    return next((c for c in candidates if c.exists()), None)


def download_video(url: str, dest_dir: Path, cookie_browser: str = "None",
                   cookies_file: Path | None = None) -> tuple[Path, str]:
    """
    Download a video with yt-dlp. Tries several YouTube player clients because
    some of them get HTTP 403 depending on the video / your network.
    """
    client_attempts = [None, ["android_vr"], ["tv_embedded"], ["web_embedded"],
                       ["tv"], ["mweb"], ["web_safari"], ["ios"]]
    if not cookies_file and cookie_browser == "None":
        cookies_file = server_cookies()
    last_error: Exception | None = None

    for clients in client_attempts:
        shutil.rmtree(dest_dir, ignore_errors=True)
        dest_dir.mkdir(parents=True, exist_ok=True)

        opts = {
            "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
            "merge_output_format": "mkv",
            "outtmpl": str(dest_dir / "source.%(ext)s"),
            "ffmpeg_location": ffmpeg_exe(),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 10,
            "fragment_retries": 10,
            "http_chunk_size": 10 * 1024 * 1024,
            "concurrent_fragment_downloads": 4,
        }
        if clients:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        if cookies_file and cookies_file.exists():
            opts["cookiefile"] = str(cookies_file)
        elif cookie_browser != "None":
            opts["cookiesfrombrowser"] = (cookie_browser.lower(),)

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                title = info.get("title", "video")
            files = [f for f in dest_dir.glob("source.*") if f.suffix not in (".part", ".ytdl")]
            if files:
                return files[0], title
            raise RuntimeError("Download finished but no file was found.")
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if re.search(r"sign in|not a bot|confirm you", str(last_error), re.I):
        raise YouTubeBlocked(str(last_error))
    raise RuntimeError(f"{last_error}\n\nTip: run `pip install -U yt-dlp` and try again.")


# --------------------------------------------------------------------------- #
# Groq: transcription + highlight selection
# --------------------------------------------------------------------------- #

def groq_call(fn, retries: int = 4):
    """Run a Groq call, waiting and retrying on rate limits."""
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if attempt < retries - 1 and ("429" in msg or "rate limit" in msg or "rate_limit" in msg):
                time.sleep(15 * (attempt + 1))
                continue
            raise


def transcribe_with_groq(client, src: Path, duration: float, model: str, language: str,
                         max_minutes: int, work_dir: Path, on_progress=None) -> list[dict]:
    """
    Transcribe the audio in 10-minute chunks (keeps every upload small).
    Returns segments: [{"start": s, "end": e, "text": "..."}, ...] in video time.
    """
    limit = min(duration, max_minutes * 60)
    chunk_len = 600
    segments: list[dict] = []
    offset = 0.0
    work_dir.mkdir(parents=True, exist_ok=True)

    while offset < limit - 1:
        length = min(chunk_len, limit - offset)
        part = work_dir / f"audio_{int(offset)}.mp3"
        proc = subprocess.run(
            [ffmpeg_exe(), "-y", "-v", "error", "-ss", f"{offset:.2f}", "-i", str(src),
             "-t", f"{length:.2f}", "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(part)],
            stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Audio extraction failed:\n{proc.stderr[-500:]}")

        data = part.read_bytes()
        kwargs = dict(file=(part.name, data), model=model, response_format="verbose_json",
                      timestamp_granularities=["segment"], temperature=0.0)
        if language:
            kwargs["language"] = language
        resp = groq_call(lambda: client.audio.transcriptions.create(**kwargs))
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        for s in d.get("segments") or []:
            text = (s.get("text") or "").strip()
            if text:
                segments.append({"start": float(s["start"]) + offset,
                                 "end": float(s["end"]) + offset, "text": text})
        part.unlink(missing_ok=True)
        offset += length
        if on_progress:
            on_progress(min(offset / limit, 1.0))
    return segments


def transcript_lines(segments: list[dict], target_len: float = 12.0) -> list[str]:
    """Merge Whisper segments into ~12 second lines:  [start-end] text"""
    lines, cur_s, cur_e, cur_t = [], None, None, []
    for seg in segments:
        if cur_s is None:
            cur_s = seg["start"]
        cur_e = seg["end"]
        cur_t.append(seg["text"])
        if cur_e - cur_s >= target_len:
            lines.append(f"[{int(cur_s)}-{int(cur_e)}] {' '.join(cur_t)}")
            cur_s, cur_e, cur_t = None, None, []
    if cur_t:
        lines.append(f"[{int(cur_s)}-{int(cur_e)}] {' '.join(cur_t)}")
    return lines


def chunk_lines(lines: list[str], max_chars: int = 16000) -> list[str]:
    chunks, cur, size = [], [], 0
    for ln in lines:
        if size + len(ln) > max_chars and cur:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


SYSTEM_PROMPT = (
    "You are an expert short-form video editor for YouTube Shorts, Instagram Reels and TikTok. "
    "Given a timestamped transcript, choose the most engaging, self-contained moments: a strong hook, "
    "an emotional peak, a surprising fact, a funny line, a valuable tip or a complete mini-story. "
    "Each clip must start at the beginning of a sentence and end when a thought is finished. "
    "Respond with valid JSON only."
)


def ask_llm_for_clips(client, model: str, chunk_text: str, k: int,
                      min_len: int, max_len: int) -> list[dict]:
    user_prompt = (
        "Transcript lines look like [start-end] text, with times in seconds.\n"
        f"Pick up to {k} clips. Each clip must be between {min_len} and {max_len} seconds long.\n"
        'Return JSON of this exact shape:\n'
        '{"clips":[{"start":<seconds>,"end":<seconds>,"score":<1-10 virality>,'
        '"title":"<catchy title under 70 chars>","hook":"<on-screen hook under 12 words>",'
        '"description":"<1-2 sentence caption>","hashtags":["#tag1","#tag2","#tag3","#tag4","#tag5"]}]}\n\n'
        f"Transcript:\n{chunk_text}"
    )
    resp = groq_call(lambda: client.chat.completions.create(
        model=model, temperature=0.3,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
    ))
    raw = resp.choices[0].message.content or "{}"
    try:
        return json.loads(raw).get("clips", [])
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)).get("clips", []) if m else []


def find_ai_clips(client, model: str, segments: list[dict], duration: float,
                  n_clips: int, min_len: int, max_len: int) -> list[dict]:
    candidates: list[dict] = []
    for chunk in chunk_lines(transcript_lines(segments)):
        for c in ask_llm_for_clips(client, model, chunk, n_clips, min_len, max_len):
            try:
                start, end = float(c["start"]), float(c["end"])
            except (KeyError, TypeError, ValueError):
                continue
            start = max(0.0, start)
            end = min(end, duration)
            if end - start > max_len:
                end = start + max_len
            if end - start < min(8, min_len):
                continue
            hashtags = c.get("hashtags") or []
            if isinstance(hashtags, str):
                hashtags = hashtags.split()
            candidates.append({
                "start": start, "length": end - start,
                "score": float(c.get("score", 5) or 5),
                "title": str(c.get("title", "")).strip(),
                "hook": str(c.get("hook", "")).strip(),
                "description": str(c.get("description", "")).strip(),
                "hashtags": [h if h.startswith("#") else f"#{h}" for h in hashtags][:8],
            })

    # best first, drop overlaps, keep n_clips, then order by time
    candidates.sort(key=lambda c: c["score"], reverse=True)
    chosen: list[dict] = []
    for c in candidates:
        if all(c["start"] >= o["start"] + o["length"] or c["start"] + c["length"] <= o["start"]
               for o in chosen):
            chosen.append(c)
        if len(chosen) >= n_clips:
            break
    return sorted(chosen, key=lambda c: c["start"])


# --------------------------------------------------------------------------- #
# Non-AI clip selection
# --------------------------------------------------------------------------- #

def even_starts(duration: float, clip_len: int, n_clips: int) -> list[float]:
    starts, t = [], 0.0
    while t + 3 <= duration and len(starts) < n_clips:
        starts.append(t)
        t += clip_len
    return starts


def find_loud_moments(path: Path, duration: float, clip_len: int, n_clips: int) -> list[float]:
    """Pick the non-overlapping windows with the highest average audio energy."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    if audio.size < 8000:
        return even_starts(duration, clip_len, n_clips)

    sr = 8000
    n_secs = audio.size // sr
    energy = np.sqrt((audio[: n_secs * sr].reshape(n_secs, sr) ** 2).mean(axis=1))
    if n_secs <= clip_len:
        return [0.0]

    csum = np.concatenate([[0.0], np.cumsum(energy)])
    scores = (csum[clip_len:] - csum[:-clip_len]) / clip_len
    starts: list[float] = []
    for _ in range(n_clips):
        if scores.max() <= 0:
            break
        idx = int(scores.argmax())
        starts.append(float(idx))
        scores[max(0, idx - clip_len + 1): min(len(scores), idx + clip_len)] = -1
    return sorted(starts)


# --------------------------------------------------------------------------- #
# Captions + rendering
# --------------------------------------------------------------------------- #

def srt_time(t: float) -> str:
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments: list[dict], start: float, end: float, words_per_line: int = 4) -> str:
    """Short, readable caption lines for the part of the transcript inside the clip."""
    entries = []
    for seg in segments:
        if seg["end"] <= start or seg["start"] >= end:
            continue
        words = seg["text"].split()
        if not words:
            continue
        per_word = max(seg["end"] - seg["start"], 0.1) / len(words)
        for i in range(0, len(words), words_per_line):
            grp = words[i:i + words_per_line]
            gs = max(seg["start"] + i * per_word, start)
            ge = min(seg["start"] + (i + len(grp)) * per_word, end)
            if ge - gs >= 0.2:
                entries.append((gs - start, ge - start, " ".join(grp)))
    return "".join(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n"
                   for n, (a, b, txt) in enumerate(entries, 1))


def build_filter(width: int, height: int, fit_mode: str, sub: str | None) -> tuple[str, str]:
    sub_part = f",{sub}" if sub else ""
    if fit_mode == "crop":
        vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
              f"crop={width}:{height},setsar=1,fps=30{sub_part}")
        return "-vf", vf
    graph = (
        f"[0:v]split=2[a][b];"
        f"[a]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},boxblur=25:5[bg];"
        f"[b]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30{sub_part}[v]"
    )
    return "-filter_complex", graph


def _run_ffmpeg(src, out, start, length, width, height, fit_mode, sub, cwd):
    flag, flt = build_filter(width, height, fit_mode, sub)
    cmd = [ffmpeg_exe(), "-y", "-v", "error",
           "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{length:.2f}", flag, flt]
    if flag == "-filter_complex":
        cmd += ["-map", "[v]", "-map", "0:a?"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
    return subprocess.run(cmd, stderr=subprocess.PIPE, text=True, cwd=str(cwd))


def render_clip(src: Path, out: Path, start: float, length: float, width: int, height: int,
                fit_mode: str, srt_text: str | None = None) -> bool:
    """Render one clip. Returns True if captions were burned in successfully."""
    sub = None
    if srt_text:
        srt_name = out.stem + ".srt"
        (out.parent / srt_name).write_text(srt_text, encoding="utf-8")
        font = int(min(width, height) * 0.058)
        margin = int(height * 0.12)
        sub = (f"subtitles={srt_name}:original_size={width}x{height}:force_style="
               f"'FontName=Arial,FontSize={font},Bold=1,Outline=4,Shadow=0,Alignment=2,"
               f"MarginV={margin},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000'")

    proc = _run_ffmpeg(src, out, start, length, width, height, fit_mode, sub, out.parent)
    if proc.returncode == 0:
        return bool(sub)
    if sub:  # captions failed (e.g. ffmpeg build without libass) -> retry without them
        proc = _run_ffmpeg(src, out, start, length, width, height, fit_mode, None, out.parent)
        if proc.returncode == 0:
            return False
    raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-800:]}")


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="AI Shorts Generator", page_icon="🎬", layout="wide")
st.title("🎬 AI Shorts Generator")
st.caption("Turn any long video into vertical clips for YouTube Shorts, Instagram Reels and TikTok "
           "— powered by Groq.")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:10]
    st.session_state.clips = []
    st.session_state.source = None       # (path, title, duration, key)
    st.session_state.transcripts = {}    # cache: key -> segments

session_dir = WORK_ROOT / st.session_state.session_id


def default_api_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:  # noqa: BLE001  (no secrets file)
        pass
    return os.environ.get("GROQ_API_KEY", "")


with st.sidebar:
    st.header("⚙️ Settings")

    with st.expander("🔑 Groq API", expanded=not default_api_key()):
        api_key = st.text_input("Groq API key", value=default_api_key(), type="password",
                                help="Free key: https://console.groq.com/keys  "
                                     "(or set the GROQ_API_KEY environment variable)")
        whisper_model = st.selectbox("Transcription model", WHISPER_MODELS)
        llm_model = st.selectbox("Highlight-picking model", LLM_MODELS)
        language = st.text_input("Spoken language code (optional)", placeholder="en, hi, ur, es ...",
                                 help="Leave empty to auto-detect.").strip().lower()
        max_minutes = st.slider("Analyze first N minutes", 5, 120, 30, step=5,
                                help="Limits transcription time and Groq usage on long videos.")

    preset_name = st.selectbox("Output format / ratio", list(PRESETS.keys()))
    width, height = PRESETS[preset_name]
    st.caption(f"Resolution: {width}×{height}")

    fit_label = st.radio("How to fit the video",
                         ["Blurred background (keeps full frame)", "Center crop (fills the screen)"])
    fit_mode = "blur" if fit_label.startswith("Blurred") else "crop"

    mode = st.radio("Clip selection", [MODE_AI, MODE_LOUD, MODE_EVEN, MODE_CUSTOM])
    max_len = st.slider("Max clip length (seconds)", 15, 90, 45, step=5,
                        help="YouTube Shorts allow up to 3 min, Reels up to 90 s.")
    n_clips, custom_start, custom_end = 3, "0:00", "0:30"
    if mode == MODE_CUSTOM:
        custom_start = st.text_input("Start (mm:ss or hh:mm:ss)", "0:00")
        custom_end = st.text_input("End (mm:ss or hh:mm:ss)", "0:30")
    else:
        n_clips = st.slider("Number of clips", 1, 10, 3)

    burn_captions = st.checkbox("Burn in captions (needs Groq key)", value=True)

    with st.expander("🍪 Login cookies (fixes HTTP 403 / sign-in errors)"):
        cookie_browser = st.selectbox(
            "Use cookies from browser",
            ["None", "Chrome", "Firefox", "Edge", "Brave", "Opera", "Safari"],
            help="Works when you run the app on your own computer. Close the browser first if it fails.")
        cookies_upload = st.file_uploader("...or upload cookies.txt", type=["txt"])

tab_url, tab_upload = st.tabs(["🔗 Paste a link", "📁 Upload a file"])
with tab_url:
    url = st.text_input("Video URL", placeholder="https://www.youtube.com/watch?v=...")
    st.caption("Works with YouTube and many other sites (Vimeo, X, Facebook, direct .mp4 links...). "
               "YouTube sometimes blocks automated downloads — if that happens, "
               "use the **Upload a file** tab.")
with tab_upload:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "mkv", "webm", "avi"])

generate = st.button("✨ Generate Shorts", type="primary", use_container_width=True)

# --------------------------------------------------------------------------- #
# Processing
# --------------------------------------------------------------------------- #

if generate:
    needs_groq = mode == MODE_AI or burn_captions
    if not url.strip() and uploaded is None:
        st.warning("Paste a video link or upload a file first.")
        st.stop()
    if mode == MODE_AI and not api_key:
        st.warning("AI mode needs a Groq API key — add it in the sidebar, or pick another clip selection mode.")
        st.stop()
    if api_key and Groq is None:
        st.error("The `groq` package is not installed. Run: pip install groq")
        st.stop()

    client = Groq(api_key=api_key) if (api_key and Groq is not None and needs_groq) else None
    st.session_state.clips = []

    try:
        with st.status("Working on your video...", expanded=True) as status:
            # 1. Source video ------------------------------------------------
            cached = st.session_state.source
            if uploaded is not None:
                session_dir.mkdir(parents=True, exist_ok=True)
                src = session_dir / f"upload_{uploaded.name}"
                src.write_bytes(uploaded.getbuffer())
                title = Path(uploaded.name).stem
                source_key = f"upload:{uploaded.name}:{uploaded.size}"
            else:
                source_key = url.strip()
                if cached and cached[3] == source_key and Path(cached[0]).exists():
                    src, title = Path(cached[0]), cached[1]
                    st.write("Using previously downloaded video.")
                else:
                    st.write("⬇️ Downloading video...")
                    cookies_path = None
                    if cookies_upload is not None:
                        cookies_path = WORK_ROOT / f"{st.session_state.session_id}_cookies.txt"
                        cookies_path.write_bytes(cookies_upload.getbuffer())
                    src, title = download_video(source_key, session_dir, cookie_browser, cookies_path)

            duration = get_duration(src)
            st.session_state.source = (str(src), title, duration, source_key)
            st.write(f"**{title}** — {fmt_time(duration)}")

            # 2. Transcript (AI mode or captions) ----------------------------
            segments: list[dict] = []
            if client is not None:
                t_key = (source_key, whisper_model, language, max_minutes)
                if t_key in st.session_state.transcripts:
                    segments = st.session_state.transcripts[t_key]
                    st.write("Using cached transcript.")
                else:
                    st.write("🎙️ Transcribing with Groq Whisper...")
                    bar = st.progress(0.0)
                    segments = transcribe_with_groq(client, src, duration, whisper_model, language,
                                                    max_minutes, session_dir / "audio",
                                                    on_progress=bar.progress)
                    st.session_state.transcripts[t_key] = segments
                st.write(f"Transcript ready: {len(segments)} segments.")

            # 3. Choose clips ------------------------------------------------
            min_len = max(10, max_len // 2)
            plan: list[dict] = []
            if mode == MODE_CUSTOM:
                start = parse_time(custom_start)
                end = min(parse_time(custom_end), duration)
                if end - start < 1:
                    raise ValueError("End time must be after the start time.")
                plan = [{"start": start, "length": end - start}]
            elif mode == MODE_AI:
                if not segments:
                    st.warning("No speech was found in the video — falling back to loudest moments.")
                    plan = [{"start": s, "length": min(max_len, duration - s)}
                            for s in find_loud_moments(src, duration, max_len, n_clips)]
                else:
                    st.write("🧠 Asking the AI to pick the best moments...")
                    plan = find_ai_clips(client, llm_model, segments, duration, n_clips, min_len, max_len)
                    if not plan:
                        st.warning("The AI returned no usable clips — falling back to loudest moments.")
                        plan = [{"start": s, "length": min(max_len, duration - s)}
                                for s in find_loud_moments(src, duration, max_len, n_clips)]
            elif mode == MODE_LOUD:
                plan = [{"start": s, "length": min(max_len, duration - s)}
                        for s in find_loud_moments(src, duration, max_len, n_clips)]
            else:
                plan = [{"start": s, "length": min(max_len, duration - s)}
                        for s in even_starts(duration, max_len, n_clips)]

            if not plan:
                raise ValueError("The video is too short to make clips.")

            # 4. Render ------------------------------------------------------
            out_dir = session_dir / "clips"
            out_dir.mkdir(parents=True, exist_ok=True)
            bar = st.progress(0.0)
            clips, caption_warning = [], False
            for i, item in enumerate(plan, start=1):
                s, length = item["start"], item["length"]
                st.write(f"🎞️ Rendering clip {i}/{len(plan)} ({fmt_time(s)} → {fmt_time(s + length)})...")
                safe = re.sub(r"[^\w\-]+", "_", item.get("title") or title)[:40]
                out = out_dir / f"{safe}_{i}.mp4"
                srt = build_srt(segments, s, s + length) if (burn_captions and segments) else None
                burned = render_clip(src, out, s, length, width, height, fit_mode, srt or None)
                if srt and not burned:
                    caption_warning = True
                clips.append({**item, "path": str(out), "captions": burned})
                bar.progress(i / len(plan))

            st.session_state.clips = clips
            status.update(label=f"Done! Created {len(clips)} clip(s).", state="complete")
            if caption_warning:
                st.warning("Captions could not be burned in (your ffmpeg build may lack subtitle "
                           "support). Clips were created without captions. Installing a full system "
                           "ffmpeg fixes this.")

    except YouTubeBlocked:
        st.error("🚫 YouTube blocked the download (it is asking for a sign-in / bot check).")
        st.info(
            "**No account needed — use the “📁 Upload a file” tab instead.**\n\n"
            "Download the video to your device first (for example with the YouTube app's "
            "Download button, or any downloader you trust), then upload the file here. "
            "Everything else — AI moment picking, captions and ratio formatting — works the same."
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Something went wrong: {exc}")

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

if st.session_state.clips:
    st.subheader("Your clips")
    per_row = 3
    clips = st.session_state.clips
    for row_start in range(0, len(clips), per_row):
        cols = st.columns(per_row)
        for j, clip in enumerate(clips[row_start:row_start + per_row]):
            i = row_start + j
            path = Path(clip["path"])
            if not path.exists():
                continue
            with cols[j]:
                data = path.read_bytes()
                st.video(data)
                if clip.get("title"):
                    st.markdown(f"**{clip['title']}**")
                if clip.get("hook"):
                    st.caption(f"🪝 Hook: {clip['hook']}")
                st.caption(f"Clip {i + 1} • {fmt_time(clip['start'])} → "
                           f"{fmt_time(clip['start'] + clip['length'])}"
                           + (f" • score {clip['score']:.0f}/10" if clip.get("score") else ""))
                if clip.get("description") or clip.get("hashtags"):
                    st.code(f"{clip.get('title', '')}\n\n{clip.get('description', '')}\n\n"
                            f"{' '.join(clip.get('hashtags', []))}".strip(), language=None)
                st.download_button("⬇️ Download", data=data, file_name=path.name,
                                   mime="video/mp4", key=f"dl_{i}", use_container_width=True)

st.divider()
st.caption("Only download and re-post content you own or have permission to use. "
           "Respect copyright and each platform's terms of service.")
