"""
Shorts Generator
----------------
Paste a video link (YouTube or any site supported by yt-dlp), or upload a file,
and get vertical short clips ready for YouTube Shorts, Instagram Reels, TikTok, etc.

Run with:  streamlit run app.py
"""

import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import streamlit as st
import yt_dlp

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

# Output presets: name -> (width, height)
PRESETS = {
    "YouTube Shorts / Reels / TikTok (9:16)": (1080, 1920),
    "Instagram Portrait Post (4:5)": (1080, 1350),
    "Square (1:1)": (1080, 1080),
    "Landscape (16:9)": (1920, 1080),
}

WORK_ROOT = Path(tempfile.gettempdir()) / "shorts_generator"
WORK_ROOT.mkdir(parents=True, exist_ok=True)


def ffmpeg_exe() -> str:
    """Use system ffmpeg if available, otherwise the bundled binary."""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def parse_time(text: str) -> float:
    """Parse 'ss', 'mm:ss' or 'hh:mm:ss' into seconds."""
    parts = [float(p) for p in text.strip().split(":")]
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def get_duration(path: Path) -> float:
    """Read duration by parsing `ffmpeg -i` output (no ffprobe needed)."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-i", str(path)],
        stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError("Could not read the video duration.")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def download_video(url: str, dest_dir: Path, cookie_browser: str = "None",
                   cookies_file: Path | None = None) -> tuple[Path, str]:
    """
    Download a video with yt-dlp. Returns (file_path, title).

    YouTube often answers with HTTP 403 for some player clients, so we try
    several clients one after another until one works.
    """
    # None = yt-dlp default clients; others are fallbacks for 403 errors
    client_attempts = [None, ["tv"], ["mweb"], ["android_vr"], ["web_safari"], ["ios"]]
    last_error: Exception | None = None

    for clients in client_attempts:
        # start each attempt from a clean folder (removes partial files)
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
            "http_chunk_size": 10 * 1024 * 1024,  # chunked download avoids many 403s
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
            continue

    raise RuntimeError(
        f"{last_error}\n\nTips: 1) run `pip install -U yt-dlp`, "
        "2) pick your browser under 'Login cookies' in the sidebar (while logged in to YouTube), "
        "3) try a different video."
    )


def find_loud_moments(path: Path, duration: float, clip_len: int, n_clips: int) -> list[float]:
    """
    Simple 'highlight' detector: finds the non-overlapping windows with the
    highest average audio energy (loud moments often = laughs, reactions, hype).
    Returns a sorted list of start times in seconds.
    """
    cmd = [
        ffmpeg_exe(), "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    if audio.size < 8000:  # no usable audio -> fall back to even split
        return even_starts(duration, clip_len, n_clips)

    sr = 8000
    n_secs = audio.size // sr
    per_sec = audio[: n_secs * sr].reshape(n_secs, sr)
    energy = np.sqrt((per_sec ** 2).mean(axis=1))  # RMS per second

    if n_secs <= clip_len:
        return [0.0]

    # Sliding-window mean energy
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    window_scores = (csum[clip_len:] - csum[:-clip_len]) / clip_len  # len = n_secs-clip_len+1

    starts: list[float] = []
    scores = window_scores.copy()
    for _ in range(n_clips):
        if scores.max() <= 0:
            break
        idx = int(scores.argmax())
        starts.append(float(idx))
        lo, hi = max(0, idx - clip_len + 1), min(len(scores), idx + clip_len)
        scores[lo:hi] = -1  # block overlapping windows
    return sorted(starts)


def even_starts(duration: float, clip_len: int, n_clips: int) -> list[float]:
    starts, t = [], 0.0
    while t + 3 <= duration and len(starts) < n_clips:
        starts.append(t)
        t += clip_len
    return starts


def build_filter(width: int, height: int, fit_mode: str) -> tuple[str, str]:
    """Return (flag, filter_string) for ffmpeg. fit_mode: 'crop' or 'blur'."""
    if fit_mode == "crop":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps=30"
        )
        return "-vf", vf
    graph = (
        f"[0:v]split=2[a][b];"
        f"[a]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},boxblur=25:5[bg];"
        f"[b]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=30[v]"
    )
    return "-filter_complex", graph


def render_clip(src: Path, out: Path, start: float, length: float,
                width: int, height: int, fit_mode: str) -> None:
    flag, flt = build_filter(width, height, fit_mode)
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error",
        "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{length:.2f}",
        flag, flt,
    ]
    if flag == "-filter_complex":
        cmd += ["-map", "[v]", "-map", "0:a?"]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-800:]}")


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="Shorts Generator", page_icon="🎬", layout="wide")

st.title("🎬 Shorts Generator")
st.caption("Turn any long video into vertical clips for YouTube Shorts, Instagram Reels and TikTok.")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:10]
    st.session_state.clips = []
    st.session_state.source = None  # (path, title, duration, url)

session_dir = WORK_ROOT / st.session_state.session_id

# ---- Sidebar settings ------------------------------------------------------ #
with st.sidebar:
    st.header("⚙️ Settings")
    preset_name = st.selectbox("Output format / ratio", list(PRESETS.keys()))
    width, height = PRESETS[preset_name]
    st.caption(f"Resolution: {width}×{height}")

    fit_label = st.radio(
        "How to fit the video",
        ["Blurred background (keeps full frame)", "Center crop (fills the screen)"],
    )
    fit_mode = "blur" if fit_label.startswith("Blurred") else "crop"

    with st.expander("🍪 Login cookies (fixes HTTP 403 / sign-in errors)"):
        cookie_browser = st.selectbox(
            "Use cookies from browser", ["None", "Chrome", "Firefox", "Edge", "Brave", "Opera", "Safari"],
            help="Works when you run the app on your own computer. Close the browser first if it fails.",
        )
        cookies_upload = st.file_uploader("...or upload cookies.txt", type=["txt"])

    clip_len = st.slider("Clip length (seconds)", 10, 90, 30, step=5,
                         help="YouTube Shorts allow up to 3 min, Reels up to 90 s.")
    mode = st.radio(
        "Clip selection",
        ["Auto highlights (loudest moments)", "Split evenly from the start", "Custom time range"],
    )
    n_clips = 1
    custom_start, custom_end = "0:00", "0:30"
    if mode != "Custom time range":
        n_clips = st.slider("Number of clips", 1, 10, 3)
    else:
        custom_start = st.text_input("Start (mm:ss or hh:mm:ss)", "0:00")
        custom_end = st.text_input("End (mm:ss or hh:mm:ss)", "0:30")

# ---- Input ----------------------------------------------------------------- #
tab_url, tab_upload = st.tabs(["🔗 Paste a link", "📁 Upload a file"])
with tab_url:
    url = st.text_input("Video URL", placeholder="https://www.youtube.com/watch?v=...")
with tab_upload:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "mkv", "webm", "avi"])

generate = st.button("✨ Generate Shorts", type="primary", use_container_width=True)

# ---- Processing ------------------------------------------------------------ #
if generate:
    if not url.strip() and uploaded is None:
        st.warning("Paste a video link or upload a file first.")
        st.stop()

    st.session_state.clips = []
    try:
        # 1. Get the source video
        with st.status("Getting your video...", expanded=True) as status:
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
                    st.write("Downloading video...")
                    cookies_path = None
                    if cookies_upload is not None:
                        session_dir.mkdir(parents=True, exist_ok=True)
                        cookies_path = WORK_ROOT / f"{st.session_state.session_id}_cookies.txt"
                        cookies_path.write_bytes(cookies_upload.getbuffer())
                    src, title = download_video(source_key, session_dir, cookie_browser, cookies_path)

            duration = get_duration(src)
            st.session_state.source = (str(src), title, duration, source_key)
            st.write(f"**{title}** — {fmt_time(duration)}")

            # 2. Decide clip start times
            if mode == "Custom time range":
                start = parse_time(custom_start)
                end = min(parse_time(custom_end), duration)
                if end - start < 1:
                    raise ValueError("End time must be after the start time.")
                segments = [(start, end - start)]
            else:
                if mode.startswith("Auto"):
                    st.write("Analyzing audio for highlights...")
                    starts = find_loud_moments(src, duration, clip_len, n_clips)
                else:
                    starts = even_starts(duration, clip_len, n_clips)
                segments = [(s, min(clip_len, duration - s)) for s in starts]

            if not segments:
                raise ValueError("The video is too short to make clips.")

            # 3. Render
            out_dir = session_dir / "clips"
            out_dir.mkdir(parents=True, exist_ok=True)
            progress = st.progress(0.0)
            clips = []
            for i, (s, length) in enumerate(segments, start=1):
                st.write(f"Rendering clip {i}/{len(segments)} "
                         f"({fmt_time(s)} → {fmt_time(s + length)})...")
                safe = re.sub(r"[^\w\-]+", "_", title)[:40]
                out = out_dir / f"{safe}_short_{i}.mp4"
                render_clip(src, out, s, length, width, height, fit_mode)
                clips.append({"path": str(out), "start": s, "length": length})
                progress.progress(i / len(segments))

            st.session_state.clips = clips
            status.update(label=f"Done! Created {len(clips)} clip(s).", state="complete")

    except Exception as exc:  # noqa: BLE001
        st.error(f"Something went wrong: {exc}")

# ---- Results --------------------------------------------------------------- #
if st.session_state.clips:
    st.subheader("Your clips")
    cols = st.columns(min(3, len(st.session_state.clips)))
    for i, clip in enumerate(st.session_state.clips):
        path = Path(clip["path"])
        if not path.exists():
            continue
        with cols[i % len(cols)]:
            st.video(path.read_bytes())
            st.caption(f"Clip {i + 1} • {fmt_time(clip['start'])} → "
                       f"{fmt_time(clip['start'] + clip['length'])}")
            st.download_button(
                "⬇️ Download", data=path.read_bytes(), file_name=path.name,
                mime="video/mp4", key=f"dl_{i}", use_container_width=True,
            )

st.divider()
st.caption("Only download and re-post content you own or have permission to use. "
           "Respect copyright and each platform's terms of service.")
