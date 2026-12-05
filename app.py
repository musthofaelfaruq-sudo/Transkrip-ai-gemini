import json
import mimetypes
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from google import genai
from google.genai import types
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
TMP = ROOT / "tmp"
OUT = ROOT / "outputs"
TMP.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

MAX_MB = 50
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

ALLOWED = {".mp4", ".m4a", ".mp3", ".wav", ".ogg", ".webm", ".mpeg", ".mpga", ".flac"}
ALLOWED_MODELS = {"gemini-3.5-flash-lite", "gemini-3.8-flash"}
LANG_NAMES = {
    "ar": "Arab",
    "id": "Indonesia",
    "en": "Inggris",
    "ms": "Melayu",
    "tr": "Turki",
    "ur": "Urdu",
}


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", api_key_configured=bool(os.getenv("GEMINI_API_KEY")))


def download_from_url(url: str, folder: Path) -> Path:
    if not url.startswith(("https://", "http://")):
        raise ValueError("Tautan harus diawali http:// atau https://")
    target = str(folder / "facebook_media.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        f"bestaudio[filesize<{MAX_MB}M]/bestaudio/best[filesize<{MAX_MB}M]",
        "--max-filesize",
        f"{MAX_MB}M",
        "-o",
        target,
        url,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if p.returncode:
        detail = (p.stderr or p.stdout)[-600:]
        raise RuntimeError(
            "Link gagal diambil. Video mungkin privat, perlu login, atau dibatasi Facebook. "
            "Unduh videonya ke tablet lalu gunakan tab Unggah file. " + detail
        )
    files = [x for x in folder.glob("facebook_media.*") if x.is_file()]
    if not files:
        raise RuntimeError("File media dari tautan tidak ditemukan.")
    return files[0]


def format_srt_stamp(sec: float) -> str:
    ms = max(0, int(float(sec) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@app.post("/api/transcribe")
def transcribe():
    work = TMP / uuid.uuid4().hex
    work.mkdir(parents=True, exist_ok=True)
    uploaded_remote = None
    client = None
    try:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            return jsonify(error="Server belum dikonfigurasi: GEMINI_API_KEY belum diatur."), 503

        if request.files.get("file") and request.files["file"].filename:
            f = request.files["file"]
            ext = Path(secure_filename(f.filename)).suffix.lower()
            if ext not in ALLOWED:
                return jsonify(error="Format tidak didukung. Gunakan MP4, M4A, MP3, WAV, OGG, WebM, atau FLAC."), 400
            media = work / ("upload" + ext)
            f.save(media)
        elif request.form.get("url", "").strip():
            media = download_from_url(request.form["url"].strip(), work)
        else:
            return jsonify(error="Pilih file atau masukkan link Facebook."), 400

        if media.stat().st_size > MAX_MB * 1024 * 1024:
            return jsonify(error=f"File lebih dari {MAX_MB} MB. Kompres atau potong video terlebih dahulu."), 413

        lang_code = request.form.get("language", "").strip()
        lang_label = LANG_NAMES.get(lang_code, "")
        model = request.form.get("model", "gemini-3.5-flash-lite")
        if model not in ALLOWED_MODELS:
            model = "gemini-3.5-flash-lite"

        client = genai.Client(api_key=key)
        mime_type, _ = mimetypes.guess_type(str(media))
        upload_cfg = {"mime_type": mime_type} if mime_type else None
        uploaded_remote = client.files.upload(file=str(media), config=upload_cfg)

        # Tunggu jika file video masih diproses oleh Gemini Files API
        waited = 0
        while getattr(uploaded_remote.state, "name", "") == "PROCESSING" and waited < 120:
            time.sleep(2)
            waited += 2
            uploaded_remote = client.files.get(name=uploaded_remote.name)

        if getattr(uploaded_remote.state, "name", "") == "FAILED":
            raise RuntimeError("Gemini gagal memproses file media ini.")

        lang_instruction = (
            f"dalam bahasa {lang_label}" if lang_label else "sesuai bahasa aslinya (deteksi otomatis)"
        )
        prompt = (
            f"Transkripsikan seluruh ucapan dalam media ini secara akurat dan lengkap {lang_instruction}. "
            "Jangan meringkas dan jangan menerjemahkan. "
            "Kembalikan HANYA JSON valid dengan format persis seperti ini: "
            '{"language": "<nama bahasa>", "text": "<teks transkrip lengkap>", '
            '"segments": [{"start": 0.0, "end": 4.5, "text": "<teks segmen>"}]}. '
            "Pastikan start dan end berupa angka detik berurutan."
        )

        response = client.models.generate_content(
            model=model,
            contents=[prompt, uploaded_remote],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

        raw = (response.text or "").strip()
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"language": lang_label or "terdeteksi otomatis", "text": raw, "segments": []}

        text = str(payload.get("text", "")).strip()
        segments = payload.get("segments") or []
        if not text and segments:
            text = " ".join(str(s.get("text", "")).strip() for s in segments).strip()

        rid = uuid.uuid4().hex
        (OUT / f"{rid}.txt").write_text(text, encoding="utf-8")

        srt_lines = []
        for i, seg in enumerate(segments, 1):
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            start = format_srt_stamp(seg.get("start", 0))
            end = format_srt_stamp(seg.get("end", 0))
            srt_lines.append(f"{i}\n{start} --> {end}\n{seg_text}\n")
        if not srt_lines and text:
            srt_lines.append(f"1\n00:00:00,000 --> 00:00:10,000\n{text}\n")
        (OUT / f"{rid}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

        return jsonify(
            id=rid,
            text=text,
            segments=segments,
            language=payload.get("language", lang_label or "terdeteksi otomatis"),
            txt_url=f"/download/{rid}/txt",
            srt_url=f"/download/{rid}/srt",
        )
    except subprocess.TimeoutExpired:
        return jsonify(error="Pengambilan video terlalu lama. Coba unggah file secara langsung."), 504
    except Exception as e:
        return jsonify(error=str(e)), 500
    finally:
        if client and uploaded_remote and getattr(uploaded_remote, "name", None):
            try:
                client.files.delete(name=uploaded_remote.name)
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)


@app.get("/download/<rid>/<kind>")
def download(rid, kind):
    if kind not in {"txt", "srt"}:
        return "Not found", 404
    path = OUT / f"{rid}.{kind}"
    if not path.exists():
        return "File tidak ditemukan.", 404
    return send_file(path, as_attachment=True, download_name=f"transkrip.{kind}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
