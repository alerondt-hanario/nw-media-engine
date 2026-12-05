#!/usr/bin/env python3
"""NEWWAY Reel v2 / Broadcast v3.0 builder — script spec (reel.json) -> TTS shards -> timings -> HyperFrames project.

Sub-commands
  shards      : split the spec's karaoke parts into N TTS shard files (one part per line) + parts.json
  assemble    : join per-part WAVs (chunk_XX.wav) with natural pauses -> raw voice WAV + timings.json
  fake-timings: estimate timings from text length (local preview without TTS)
  build       : copy templates/nw_reel_v2, download & normalize ephemeral motion B-roll videos
                (`bg_video`), unique photos (`bg_url`), and brand/bag thumbnails (`thumb_url`) into
                local `assets/` (0 MB on GDrive), statically inject `<video data-start data-duration>`
                for deterministic 30fps HyperFrames rendering, and write `bgm_config.json`.
"""
import argparse
import base64
import gzip
import html as html_lib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SR = 24000
FPS = 30
LEAD_IN = 0.20     # silence before first sentence
INTRA = 0.28       # pause between the 2 parts of one slide
INTER = 0.50       # pause at slide change
TAIL = 1.40        # hold on the CTA after the last word
XF = 0.45          # crossfade duration between slides

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"


def load_spec(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    assert spec.get("slides"), "spec has no slides"
    for i, s in enumerate(spec["slides"], 1):
        assert s.get("parts"), f"slide {i} has no parts"
        for p in s["parts"]:
            assert p.get("display") and p.get("tts"), f"slide {i}: part needs display + tts"
            assert "\n" not in p["tts"], "tts must be single-line"
    return spec


def flat_parts(spec):
    out = []
    for si, s in enumerate(spec["slides"]):
        for pi, p in enumerate(s["parts"]):
            out.append({"index": len(out), "slide": si, "part": pi, "display": p["display"].strip(), "tts": p["tts"].strip()})
    return out


def cmd_shards(a):
    spec = load_spec(a.spec)
    parts = flat_parts(spec)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, min(a.shards, len(parts)))
    # balance by characters (greedy, contiguous blocks keep order simple)
    total = sum(len(p["tts"]) for p in parts)
    target = total / n
    shards, cur, acc = [], [], 0
    for p in parts:
        if cur and acc + len(p["tts"]) / 2 > target * (len(shards) + 1) and len(shards) < n - 1:
            shards.append(cur)
            cur = []
        cur.append(p)
        acc += len(p["tts"])
    shards.append(cur)
    manifest = []
    for k, sh in enumerate(shards):
        (out / f"shard_{k}.txt").write_text("\n".join(p["tts"] for p in sh) + "\n", encoding="utf-8")
        manifest.append({"shard": k, "offset": sh[0]["index"], "count": len(sh), "chars": sum(len(p["tts"]) for p in sh)})
    (out / "parts.json").write_text(json.dumps({"parts": parts, "shards": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    # matrix helper for GitHub Actions
    print("MATRIX=" + json.dumps([m["shard"] for m in manifest]))


def read_pcm16(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: need 24k mono s16"
        return w.readframes(w.getnframes())


def build_timings(spec, durations):
    """durations[i] = speech seconds of flat part i -> timings dict (all seconds)."""
    parts = flat_parts(spec)
    t = LEAD_IN
    slides = []
    k = 0
    n_sl = len(spec["slides"])
    for si, s in enumerate(spec["slides"]):
        st = 0.0 if si == 0 else t
        plist = []
        for pi, _ in enumerate(s["parts"]):
            d = durations[k]
            p_start = t
            speech_end = t + d
            last_in_slide = pi == len(s["parts"]) - 1
            pause = (TAIL if si == n_sl - 1 else INTER) if last_in_slide else INTRA
            t = speech_end + pause
            plist.append({"start_s": round(p_start, 3), "speech_end_s": round(speech_end, 3), "end_s": round(t, 3),
                          "display": parts[k]["display"]})
            k += 1
        slides.append({"start_s": round(st, 3), "end_s": round(t, 3), "parts": plist})
    total = math.ceil(t * FPS) / FPS
    slides[-1]["end_s"] = round(total, 3)
    slides[-1]["parts"][-1]["end_s"] = round(total, 3)
    return {"fps": FPS, "total_s": round(total, 3), "lead_in": LEAD_IN, "intra": INTRA, "inter": INTER, "tail": TAIL,
            "slides": slides}


def cmd_assemble(a):
    spec = load_spec(a.spec)
    parts = flat_parts(spec)
    cdir = Path(a.chunks_dir)
    pcms = [read_pcm16(cdir / f"chunk_{p['index']:02d}.wav") for p in parts]
    durs = [len(x) / 2 / SR for x in pcms]
    tm = build_timings(spec, durs)
    buf = bytearray()
    k = 0
    for s in tm["slides"]:
        for p in s["parts"]:
            pos = int(round(p["start_s"] * SR)) * 2
            if len(buf) < pos:
                buf.extend(b"\x00" * (pos - len(buf)))
            buf.extend(pcms[k])
            k += 1
    end = int(round(tm["total_s"] * SR)) * 2
    buf.extend(b"\x00" * max(0, end - len(buf)))
    del buf[end:]
    with wave.open(a.out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(bytes(buf))
    tm["speech_s"] = round(sum(durs), 3)
    tm["part_durations_s"] = [round(d, 3) for d in durs]
    Path(a.out_timings).write_text(json.dumps(tm, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total_s": tm["total_s"], "speech_s": tm["speech_s"], "parts": len(durs)}))


def cmd_fake(a):
    spec = load_spec(a.spec)
    durs = [max(2.0, len(p["tts"]) / a.cps) for p in flat_parts(spec)]
    tm = build_timings(spec, durs)
    tm["estimated"] = True
    Path(a.out_timings).write_text(json.dumps(tm, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total_s": tm["total_s"]}))


# ---------- Broadcast v3.0 Ephemeral Media Downloader & Static HTML Video Injector ----------

RICH_SPEC_RE = re.compile(r"(<script>\s*window\.__RICH_SPEC\s*=\s*)(\{.*?\})(\s*;\s*</script>)", re.S)


def _extract_rich_spec(html_text):
    m = RICH_SPEC_RE.search(html_text)
    if not m:
        return None, None
    try:
        return json.loads(m.group(2)), m
    except Exception as e:
        print(f"WARN: failed to parse window.__RICH_SPEC: {e}")
        return None, None


def _curl_download(url, dst_path, timeout=45):
    proc = subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "--max-time", str(timeout),
         "-A", UA, "-o", str(dst_path), url],
        capture_output=True, text=True,
    )
    return proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 1024


def _prep_video_broll(idx, url, target_dur, bg_dir, tmp_dir):
    raw_mp4 = tmp_dir / f"raw_vid_{idx:02d}.mp4"
    out_mp4 = bg_dir / f"vid_{idx:02d}.mp4"
    out_poster = bg_dir / f"vid_{idx:02d}_poster.jpg"
    try:
        if not _curl_download(url, raw_mp4, timeout=50):
            print(f"WARN: slide {idx} bg_video download failed: {url}")
            return None, None
        clip_len = round(max(2.0, target_dur + 0.75), 3)
        # Probe source duration so we only loop a finite number of times (NEVER infinite -stream_loop -1)
        src_dur = 10.0
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(raw_mp4)],
            capture_output=True, text=True, timeout=15,
        )
        try:
            d_val = float((pr.stdout or "").strip())
            if d_val > 0.5:
                src_dur = d_val
        except Exception:
            pass
        loop_n = max(0, math.ceil((clip_len + 0.5) / src_dur) - 1)
        # Normalize to 720x1280 @ 30fps (matches native 720p B-roll height, ultra-fast transcode & low Chromium RSS),
        # dense keyframes (-g 15) for deterministic HyperFrames seeking, muted (-an)
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if loop_n > 0:
            cmd += ["-stream_loop", str(loop_n)]
        cmd += [
            "-i", str(raw_mp4),
            "-vf", "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,setsar=1,fps=30",
            "-an", "-c:v", "libx264", "-preset", "superfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-g", "15", "-threads", "2", "-movflags", "+faststart",
            "-t", str(clip_len),
            str(out_mp4),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size < 4096:
            print(f"WARN: slide {idx} bg_video transcode failed: {r.stderr[:240]}")
            return None, None
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-ss", "0.2", "-i", str(out_mp4),
            "-frames:v", "1", "-q:v", "4", str(out_poster),
        ], capture_output=True, text=True, timeout=20)
        return f"assets/bg/{out_mp4.name}", (f"assets/bg/{out_poster.name}" if out_poster.exists() else None)
    except Exception as e:
        print(f"WARN: slide {idx} bg_video error: {e}")
        return None, None
    finally:
        if raw_mp4.exists():
            raw_mp4.unlink(missing_ok=True)


def _prep_bg_image(idx, url, bg_dir, tmp_dir):
    raw_img = tmp_dir / f"raw_img_{idx:02d}"
    out_jpg = bg_dir / f"img_{idx:02d}.jpg"
    try:
        if not _curl_download(url, raw_img, timeout=30):
            print(f"WARN: slide {idx} bg_url download failed: {url}")
            return None
        r = subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", str(raw_img),
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1",
            "-frames:v", "1", "-q:v", "3", str(out_jpg),
        ], capture_output=True, text=True, timeout=30)
        if r.returncode != 0 or not out_jpg.exists() or out_jpg.stat().st_size < 2048:
            print(f"WARN: slide {idx} bg_url convert failed: {r.stderr[:200]}")
            return None
        return f"assets/bg/{out_jpg.name}"
    except Exception as e:
        print(f"WARN: slide {idx} bg_url error: {e}")
        return None
    finally:
        if raw_img.exists():
            raw_img.unlink(missing_ok=True)


def _prep_thumb_image(si, ri, url, thumbs_dir, tmp_dir):
    raw_img = tmp_dir / f"raw_th_{si:02d}_{ri:02d}"
    out_png = thumbs_dir / f"thumb_{si:02d}_{ri:02d}.png"
    try:
        if not _curl_download(url, raw_img, timeout=25):
            print(f"WARN: slide {si} row {ri} thumb_url download failed: {url}")
            return None
        r = subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", str(raw_img),
            "-vf", "scale=260:300:force_original_aspect_ratio=decrease",
            "-frames:v", "1", str(out_png),
        ], capture_output=True, text=True, timeout=25)
        if r.returncode != 0 or not out_png.exists() or out_png.stat().st_size < 512:
            print(f"WARN: slide {si} row {ri} thumb_url convert failed: {r.stderr[:200]}")
            return None
        return f"assets/thumbs/{out_png.name}"
    except Exception as e:
        print(f"WARN: slide {si} row {ri} thumb_url error: {e}")
        return None
    finally:
        if raw_img.exists():
            raw_img.unlink(missing_ok=True)


def _resolve_bgm_config(spec, rich_spec):
    active = rich_spec or spec
    mood = str(active.get("bgm_mood") or spec.get("bgm_mood") or "auto").strip().lower()
    if mood == "none":
        return {"bgm_enabled": False, "bgm_mood": "none", "bgm_path": ""}
    if mood not in ("news_cnn", "market_pulse", "breaking_news"):
        tpl_id = str(active.get("template_id") or active.get("_template_id") or spec.get("_template_id") or "").upper()
        theme = str(active.get("theme") or spec.get("theme") or "").lower()
        if "FERTILISER" in tpl_id or "TPL_02" in tpl_id:
            mood = "market_pulse"
        elif theme == "breaking_red":
            mood = "breaking_news"
        else:
            mood = "news_cnn"
    return {"bgm_enabled": True, "bgm_mood": mood, "bgm_path": f"assets/bgm/{mood}.mp3"}


def cmd_build(a):
    spec = load_spec(a.spec)
    tm = json.loads(Path(a.timings).read_text(encoding="utf-8"))
    assert len(tm["slides"]) == len(spec["slides"]), "timings/spec slide count mismatch"
    tpl, out = Path(a.template), Path(a.out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(tpl, out, ignore=shutil.ignore_patterns("bg"))
    bg_dir = out / "assets" / "bg"
    thumbs_dir = out / "assets" / "thumbs"
    bg_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Copy fallback repo JPEGs for every slide
    for s in spec["slides"]:
        src = tpl / "assets" / "bg" / f"{s['bg']}.jpg"
        assert src.exists(), f"missing background {src}"
        shutil.copy2(src, bg_dir / src.name)

    html = (out / "index.html").read_text(encoding="utf-8")
    tpl_gz_b64 = spec.pop("_tpl_gz_b64", None)
    if tpl_gz_b64:
        try:
            html = gzip.decompress(base64.b64decode(tpl_gz_b64)).decode("utf-8")
        except Exception as e:
            print(f"WARN: _tpl_gz_b64 decode fallback: {e}")

    rich_spec, rich_match = _extract_rich_spec(html)
    active_slides = (rich_spec.get("slides") if isinstance(rich_spec, dict) and rich_spec.get("slides") else spec["slides"])
    total_s = float(tm["total_s"])
    video_count = 0
    thumb_count = 0
    static_bg_divs = []

    with tempfile.TemporaryDirectory(prefix="nw_media_") as td:
        tmp_dir = Path(td)

        # Prepare ephemeral downloads in parallel (zero bytes left on GDrive!)
        vid_jobs = {}
        img_jobs = {}
        thumb_jobs = {}

        if not getattr(a, "skip_media_dl", False):
            with ThreadPoolExecutor(max_workers=2) as ex:
                for i, s in enumerate(active_slides):
                    sl_t = tm["slides"][i]
                    st = float(sl_t["start_s"])
                    en = float(sl_t["end_s"])
                    v_start = 0.0 if i == 0 else round(max(0.0, st - 0.25), 3)
                    v_dur = round(min(total_s + 0.15, en + 0.35) - v_start, 3)

                    bg_vid = s.get("bg_video") or (spec["slides"][i].get("bg_video") if i < len(spec["slides"]) else "")
                    bg_url = s.get("bg_url") or (spec["slides"][i].get("bg_url") if i < len(spec["slides"]) else "")

                    if isinstance(bg_vid, str) and bg_vid.startswith(("http://", "https://")):
                        vid_jobs[i] = (ex.submit(_prep_video_broll, i, bg_vid, v_dur, bg_dir, tmp_dir), v_start, v_dur)
                    if isinstance(bg_url, str) and bg_url.startswith(("http://", "https://")):
                        img_jobs[i] = ex.submit(_prep_bg_image, i, bg_url, bg_dir, tmp_dir)

                    for ri, row in enumerate(s.get("rows") or []):
                        tu = row.get("thumb_url")
                        if isinstance(tu, str) and tu.startswith(("http://", "https://")):
                            thumb_jobs[(i, ri)] = ex.submit(_prep_thumb_image, i, ri, tu, thumbs_dir, tmp_dir)

                # Collect video & image results
                for i, s in enumerate(active_slides):
                    fallback_jpg = f"assets/bg/{s.get('bg') or spec['slides'][i].get('bg') or 'port_aerial'}.jpg"
                    local_vid, local_poster = None, None
                    v_start, v_dur = 0.0, 4.0
                    if i in vid_jobs:
                        fut, v_start, v_dur = vid_jobs[i]
                        local_vid, local_poster = fut.result()
                    local_img = img_jobs[i].result() if i in img_jobs else None

                    if local_vid:
                        video_count += 1
                        s["bg_video"] = local_vid
                        if i < len(spec["slides"]):
                            spec["slides"][i]["bg_video"] = local_vid
                        if local_poster:
                            s["bg_poster"] = local_poster
                        if local_img:
                            s["bg_url"] = local_img
                            if i < len(spec["slides"]):
                                spec["slides"][i]["bg_url"] = local_img
                        poster_attr = html_lib.escape(local_poster or local_img or fallback_jpg, quote=True)
                        static_bg_divs.append(
                            f'<div class="bg is-video" data-slide-bg="{i}">'
                            f'<video src="{html_lib.escape(local_vid, quote=True)}" poster="{poster_attr}" '
                            f'data-start="{v_start:.3f}" data-duration="{v_dur:.3f}" muted playsinline preload="auto"></video>'
                            f'</div>'
                        )
                    elif local_img:
                        s["bg_url"] = local_img
                        if i < len(spec["slides"]):
                            spec["slides"][i]["bg_url"] = local_img
                        static_bg_divs.append(
                            f'<div class="bg is-image" data-slide-bg="{i}">'
                            f'<img src="{html_lib.escape(local_img, quote=True)}" loading="eager" decoding="sync" alt="" />'
                            f'</div>'
                        )
                    else:
                        static_bg_divs.append(
                            f'<div class="bg is-image" data-slide-bg="{i}">'
                            f'<img src="{html_lib.escape(fallback_jpg, quote=True)}" loading="eager" decoding="sync" alt="" />'
                            f'</div>'
                        )

                # Collect brand bag thumbnail results
                for (si, ri), fut in thumb_jobs.items():
                    local_th = fut.result()
                    if local_th:
                        thumb_count += 1
                        active_slides[si]["rows"][ri]["thumb_url"] = local_th
                        if si < len(spec["slides"]) and ri < len(spec["slides"][si].get("rows") or []):
                            spec["slides"][si]["rows"][ri]["thumb_url"] = local_th

    # Re-serialize updated rich_spec back into HTML so JS reads local asset paths
    if isinstance(rich_spec, dict) and rich_match:
        new_rich_json = json.dumps(rich_spec, ensure_ascii=False).replace("</", "<\\/")
        html = html[:rich_match.start(2)] + new_rich_json + html[rich_match.end(2):]

    # Statically inject <div id="bgs" data-prebaked="1">...</div> so HyperFrames registers every <video data-start> natively
    if static_bg_divs and '<div id="bgs"></div>' in html:
        bgs_markup = '<div id="bgs" data-prebaked="1">\n      ' + "\n      ".join(static_bg_divs) + "\n    </div>"
        html = html.replace('<div id="bgs"></div>', bgs_markup, 1)

    html = html.replace("__DURATION__", f"{tm['total_s']}")
    (out / "index.html").write_text(html, encoding="utf-8")

    data = {"spec": spec, "timings": tm}
    (out / "reel-data.js").write_text("window.__REEL = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")

    bgm_cfg = _resolve_bgm_config(spec, rich_spec)
    (out / "bgm_config.json").write_text(json.dumps(bgm_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "out": str(out),
        "duration": tm["total_s"],
        "video_slides": video_count,
        "brand_thumbs": thumb_count,
        "bgm_mood": bgm_cfg["bgm_mood"],
    }))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("shards"); p.add_argument("--spec", required=True); p.add_argument("--shards", type=int, default=4); p.add_argument("--out-dir", required=True)
    p = sp.add_parser("assemble"); p.add_argument("--spec", required=True); p.add_argument("--chunks-dir", required=True); p.add_argument("--out-wav", required=True); p.add_argument("--out-timings", required=True)
    p = sp.add_parser("fake-timings"); p.add_argument("--spec", required=True); p.add_argument("--cps", type=float, default=15.0); p.add_argument("--out-timings", required=True)
    p = sp.add_parser("build"); p.add_argument("--spec", required=True); p.add_argument("--timings", required=True); p.add_argument("--template", default="templates/nw_reel_v2"); p.add_argument("--out-dir", required=True); p.add_argument("--skip-media-dl", action="store_true")
    a = ap.parse_args()
    {"shards": cmd_shards, "assemble": cmd_assemble, "fake-timings": cmd_fake, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
