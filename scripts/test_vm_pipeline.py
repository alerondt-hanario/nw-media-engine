#!/usr/bin/env python3
"""Comprehensive verification suite for Broadcast v3.1 + Pure VM Muse engine.

Tests:
1. `py_compile` across all Python files under `scripts/`
2. Broadcast v3.1 baseline restoration (`reel_v2.py`, `reel_spec.py`, `index.html`)
3. `vn_tts_guard.py` self-test + synthetic OPSEC check
4. `broll_registry.py` fail-closed `MAX_USES=1` + atomic post-QA persistence + lifecycle rows
5. `vieneu_tts_worker.py` chunking, guard pre-flight, `int8 -> fp32` fallback, ref cloning,
   Broadcast v3.1 pauses, FFmpeg EBU R128 (`-14.0 LUFS`, `48000 Hz`, mono), `--benchmark`
6. `vm_render_reel.py` 0%-browser rendering across all 8 template pillars, 17 slide types,
   4 sub-themes, monotonic highlight, and real 2-slide 1080x1920 @ 30fps MP4 + `_qa_grid.png`
   + `_thumb.jpg` passing `scripts/qa.py` & blocking second-use B-roll via `MAX_USES=1`
7. GitHub workflows SSOT verification (zero auto `repository_dispatch` in `nw-reel-v2.yml`)
"""
from __future__ import annotations

import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import broll_registry  # noqa: E402
import reel_spec  # noqa: E402
import vieneu_tts_worker  # noqa: E402
import vm_render_reel  # noqa: E402
import vn_tts_guard  # noqa: E402


def _make_speech_like_wave(seed: int, duration_s: float = 2.4, sr: int = 24000) -> np.ndarray:
    """Create a synthetic voice-like harmonic waveform for EBU R128 + audio QA tests."""
    t = np.linspace(0.0, duration_s, int(round(duration_s * sr)), endpoint=False)
    rng = np.random.default_rng(seed)
    f0 = 125.0 + (seed % 7) * 9.0
    env = 0.55 + 0.40 * np.sin(2.0 * np.pi * 2.2 * t + seed)
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        + 0.12 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
        + 0.04 * rng.normal(0.0, 1.0, len(t))
    )
    wav = (0.18 * env * sig).astype(np.float32)
    return wav


def _make_synthetic_broll(out_mp4: Path, color: str, duration_s: float = 3.5) -> None:
    """Create a tiny 30fps synthetic motion B-roll video via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=720x1280:r=30:d={duration_s}",
        "-vf",
        f"drawbox=x=0:y=0:w=720:h=1280:color={color}@0.65:t=fill",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)


def _make_test_base_dir() -> Path:
    raw = os.environ.get("TMPDIR", "").strip()
    base = (Path(raw) if raw else Path.home() / ".cache" / "nw_media" / "test_runs").expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def test_py_compile() -> None:
    py_files = sorted(SCRIPTS_DIR.glob("*.py"))
    assert len(py_files) >= 10
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print("PASS test_py_compile:", len(py_files), "files")


def test_broadcast_v31_restored() -> None:
    rv2 = (SCRIPTS_DIR / "reel_v2.py").read_text(encoding="utf-8")
    rsp = (SCRIPTS_DIR / "reel_spec.py").read_text(encoding="utf-8")
    idx = (REPO_ROOT / "templates" / "nw_reel_v2" / "index.html").read_text(encoding="utf-8")

    assert "_prep_video_broll" in rv2
    assert "bgm_config.json" in rv2
    assert "LEAD_IN = 0.20" in rv2 and "INTRA = 0.28" in rv2 and "INTER = 0.50" in rv2 and "TAIL = 1.40" in rv2
    assert "VIDEO_ONLY_POLICY" in rsp
    assert "vn_tts_guard.audit_spec" in rsp
    for token in ("slideSchedules", "focus-active", "bag-spotlight", "market_orange", "breaking_red", "macro_gold", "emerald_growth"):
        assert token in idx, f"Missing {token} in restored index.html"

    # Verify reel_spec.sanitize accepts compliant Broadcast v3.1 spec & rejects missing bg_video
    good_tts = (
        "Tại Hải Phòng, giá U rê tăng hai phảy bảy phần trăm, đạt sản lượng ba phần tư kế hoạch, "
        "vận chuyển mười hai ngàn tiu theo tuyến đường biển mới giúp doanh nghiệp tiết kiệm chi phí lưu kho."
    )
    sample = {
        "schema": "nw-reel-v2",
        "reel_id": "TEST_SPEC_V31",
        "template_id": "TPL_02_FERTILISER_NEWS",
        "title": "Bản tin giá phân bón",
        "bgm_mood": "market_pulse",
        "source_note": "Giá tham khảo ngày mười hai",
        "sources": [
            {"name": "N1", "url": "https://example.com/1"},
            {"name": "N2", "url": "https://example.com/2"},
            {"name": "N3", "url": "https://example.com/3"},
        ],
        "slides": [
            {
                "type": "hero",
                "bg": "port_aerial",
                "bg_video": "https://assets.mixkit.co/videos/41001/41001-720.mp4",
                "kicker": "Bản tin",
                "headline": "Thị trường",
                "highlight": "ổn định",
                "chips": [{"name": "U rê", "trend": "flat"}],
                "parts": [{"display": "Thị trường Hải Phòng tuần này ổn định.", "tts": good_tts}],
            },
            {
                "type": "bullets",
                "bg": "fertilizer_granules",
                "bg_video": "https://assets.mixkit.co/videos/41002/41002-720.mp4",
                "kicker": "Diễn biến",
                "headline": "Nguồn cung",
                "highlight": "dồi dào",
                "bullets": [{"icon": "▸", "text": "Giao dịch ổn định", "note": "Hải Phòng"}],
                "parts": [{"display": "Nguồn cung tại Hải Phòng duy trì ổn định.", "tts": good_tts}],
            },
            {
                "type": "stats",
                "bg": "ship_unloading_crane",
                "bg_video": "https://assets.mixkit.co/videos/41003/41003-720.mp4",
                "kicker": "Sản lượng",
                "headline": "Tăng trưởng",
                "highlight": "hai phảy bảy phần trăm",
                "stats": [{"label": "Sản lượng", "value": "12K", "unit": "TEU", "delta": "+2,7%", "dir": "up"}],
                "parts": [{"display": "Sản lượng Hải Phòng tăng hai phảy bảy phần trăm.", "tts": good_tts}],
            },
            {
                "type": "cta",
                "bg": "port_cranes_sunset",
                "bg_video": "https://assets.mixkit.co/videos/41004/41004-720.mp4",
                "tagline": "New Way Logistics đồng hành cùng doanh nghiệp",
                "parts": [{"display": "Theo dõi kênh để nhận bản tin mới nhất.", "tts": good_tts}],
            },
        ],
    }
    sanitized, _ = reel_spec.sanitize(sample)
    assert sanitized["bgm_mood"] == "market_pulse"

    bad_no_vid = json.loads(json.dumps(sample))
    del bad_no_vid["slides"][1]["bg_video"]
    try:
        reel_spec.sanitize(bad_no_vid)
        raise AssertionError("Expected VIDEO_ONLY_POLICY rejection")
    except reel_spec.Reject as exc:
        assert "VIDEO_ONLY_POLICY" in str(exc)

    print("PASS test_broadcast_v31_restored")


def test_vn_tts_guard() -> None:
    assert vn_tts_guard._run_self_tests() == 0
    bad_opsec = {
        "slides": [
            {
                "type": "bullets",
                "kicker": "Test",
                "headline": "Test",
                "parts": [{"display": "Thông báo", "tts": "Chuyến hàng trên " + "t\u00e0u ALPHA" + " cập cảng."}],
            }
        ]
    }
    res = vn_tts_guard.audit_spec(bad_opsec, require_geo=False)
    assert not res["pass"] and any("OPSEC" in e for e in res["errors"])
    print("PASS test_vn_tts_guard")


def test_broll_registry_fail_closed(work_dir: Path) -> None:
    missing_path = work_dir / "missing_registry.json"
    try:
        broll_registry.load_registry(missing_path, allow_missing=False)
        raise AssertionError("Expected RegistryError on missing file")
    except broll_registry.RegistryError:
        pass

    corrupt_path = work_dir / "corrupt.json"
    corrupt_path.write_text("{not-json", encoding="utf-8")
    try:
        broll_registry.load_registry(corrupt_path, allow_missing=False)
        raise AssertionError("Expected RegistryError on corrupt JSON")
    except broll_registry.RegistryError:
        pass

    assert not broll_registry.check_spec_unique({"slides": []}, None)["pass"]

    reg_path = work_dir / "MEDIA_USAGE_REGISTRY.json"
    v1_reg = {
        "schema": "nw-media-usage-registry-v1",
        "legacy_fallback_retired": [{"media_id": "pexels:7519262"}],
        "used_media": [
            {
                "media_id": "mixkit_video:88001",
                "canonical_url": "https://assets.mixkit.co/videos/88001/88001-720.mp4",
                "task_id": "PREV_TASK_01",
            }
        ],
    }
    reg_path.write_text(json.dumps(v1_reg), encoding="utf-8")
    loaded = broll_registry.load_registry(reg_path)

    # Check v1/v2 alias equivalence (`mixkit_video:88001` blocks `mixkit:88001` with query params)
    spec_reused = {
        "reel_id": "REUSE_ID_TEST",
        "template_id": "TPL_01_NEWS_INSIGHT",
        "slides": [{"bg_video": "https://assets.mixkit.co/videos/88001/88001-720.mp4?download=1"}],
    }
    chk_reuse = broll_registry.check_spec_unique(spec_reused, loaded)
    assert not chk_reuse["pass"] and any("MAX_USES_VIOLATION" in e for e in chk_reuse["errors"])

    # Check retired legacy ID rejection
    spec_retired = {
        "reel_id": "RETIRED_TEST",
        "template_id": "TPL_01_NEWS_INSIGHT",
        "slides": [{"bg_video": "https://www.pexels.com/video/cargo-7519262/"}],
    }
    assert not broll_registry.check_spec_unique(spec_retired, loaded)["pass"]

    # Check intra-video duplicate by canonical ID & identical local SHA-256
    clip_a = work_dir / "clip_a.mp4"
    clip_b_copy = work_dir / "clip_b_copy.mp4"
    _make_synthetic_broll(clip_a, "navy", duration_s=1.5)
    shutil.copy2(clip_a, clip_b_copy)

    spec_sha_dup = {
        "reel_id": "SHA_DUP_TEST",
        "template_id": "TPL_01_NEWS_INSIGHT",
        "slides": [{"bg_video": str(clip_a)}, {"bg_video": str(clip_b_copy)}],
    }
    chk_sha = broll_registry.check_spec_unique(spec_sha_dup, loaded)
    assert not chk_sha["pass"] and any("INTRA_VIDEO_DUPLICATE" in e for e in chk_sha["errors"])

    # Fresh unique spec: qa_passed=False MUST NOT mutate registry
    clip_c = work_dir / "clip_c.mp4"
    _make_synthetic_broll(clip_c, "darkgreen", duration_s=1.5)
    spec_ok = {
        "reel_id": "FRESH_VIDEO_01",
        "template_id": "TPL_02_FERTILISER_NEWS",
        "solution_angle": "COST_ROI_BREAKDOWN",
        "slides": [{"bg_video": str(clip_a)}, {"bg_video": str(clip_c)}],
    }
    no_write = broll_registry.record_spec_usage(spec_ok, reg_path, qa_passed=False)
    assert no_write["recorded"] is False
    assert len(broll_registry.load_registry(reg_path)["used_media"]) == 1

    # qa_passed=True atomically upgrades to v2 & locks MAX_USES=1 forever
    wrote = broll_registry.record_spec_usage(spec_ok, reg_path, qa_passed=True, task_id="FRESH_VIDEO_01")
    assert wrote["recorded"] is True and wrote["schema"] == "nw-media-usage-registry-v2"
    reg_after = broll_registry.load_registry(reg_path)
    assert reg_after["max_uses"] == 1 and len(reg_after["used_media"]) == 3

    # Re-checking same clips MUST fail closed now
    assert not broll_registry.check_spec_unique(spec_ok, reg_after)["pass"]

    rows = broll_registry.format_media_lifecycle_rows(spec_ok, task_id="FRESH_VIDEO_01", qa_verdict="PASS")
    assert len(rows) == 2 and all(len(r) == len(broll_registry.MEDIA_LIFECYCLE_HEADERS) for r in rows)
    print("PASS test_broll_registry_fail_closed")


def test_vieneu_tts_worker(work_dir: Path) -> None:
    custom_tmp = work_dir / "custom_tmp"
    custom_cache = work_dir / "custom_vieneu_cache"
    tmp_p, cache_p = vieneu_tts_worker.configure_runtime_dirs(tmp_dir=custom_tmp, cache_dir=custom_cache)
    assert tmp_p == custom_tmp.resolve() and cache_p == custom_cache.resolve()
    assert os.environ["TMPDIR"] == str(tmp_p)
    assert os.environ["VIENEU_CACHE_DIR"] == str(cache_p)

    # Chunking <= 250 chars
    long_text = (
        "Tại cảng Hải Phòng, sản lượng thông qua tăng mạnh trong quý bốn, "
        "giá cước vận tải biển biến động nhẹ hai phảy bảy phần trăm; "
        "các doanh nghiệp xuất nhập khẩu chủ động tập kết hàng sớm ba đến bốn tuần "
        "nhằm tối ưu chi phí lưu bãi và hạn chế ùn ứ tại khu vực cầu bến chính."
    )
    chunks = vieneu_tts_worker.split_vi_chunks(long_text, max_chars=90)
    assert len(chunks) >= 3 and all(1 <= len(c) <= 90 for c in chunks)

    # Voice ref check
    ref = vieneu_tts_worker.resolve_voice_ref("vi_male_nhat_phong", repo_root=REPO_ROOT)
    assert ref.name == "vi_male_nhat_phong_24kHz.wav" and ref.is_file()

    # Guard rejects bare digits / 'phẩy' BEFORE model load
    bad_spec = {
        "schema": "nw-reel-v2",
        "reel_id": "BAD_TTS",
        "slides": [{"type": "hero", "parts": [{"display": "2,7%", "tts": "Tăng 2,7% hôm nay."}]}],
    }
    try:
        vieneu_tts_worker.synthesize_spec_to_master(
            bad_spec,
            work_dir / "bad.wav",
            work_dir / "bad_timings.json",
            tmp_dir=custom_tmp,
            cache_dir=custom_cache,
            vieneu_cls=lambda **kw: (_ for _ in ()).throw(AssertionError("Model must not load when guard fails")),
        )
        raise AssertionError("Expected VN_TTS_GUARD_FAILED")
    except ValueError as exc:
        assert "VN_TTS_GUARD_FAILED" in str(exc)

    # Fake Vieneu with int8 failure -> clean fp32 fallback + denoise=True verification
    calls: list[dict[str, Any]] = []

    class FakeVieneu:
        sample_rate = 24000

        def __init__(self, precision: str = "int8", **kwargs: Any) -> None:
            if precision == "int8":
                raise RuntimeError("Simulated CPU without VNNI for int8")
            self.precision = precision

        def infer(self, text: str, ref_audio: str = "", denoise: bool = False) -> np.ndarray:
            calls.append({"text": text, "ref_audio": ref_audio, "denoise": denoise, "precision": self.precision})
            return _make_speech_like_wave(len(calls), duration_s=1.8, sr=24000)

    good_spec = {
        "schema": "nw-reel-v2",
        "reel_id": "TEST_VIENEU_OK",
        "slides": [
            {
                "type": "hero",
                "kicker": "Hải Phòng",
                "headline": "Vận tải",
                "parts": [
                    {"display": "Tại Hải Phòng, sản lượng tăng 2,7%.", "tts": "Tại Hải Phòng, sản lượng tăng hai phảy bảy phần trăm."},
                    {"display": "Đạt 12.000 TEU trong tuần.", "tts": "Đạt mười hai ngàn tiu trong tuần."},
                ],
            },
            {
                "type": "cta",
                "tagline": "New Way Logistics",
                "parts": [
                    {"display": "Theo dõi NEWWAY Logistics.", "tts": "Theo dõi New Way Logistics ngay hôm nay."},
                ],
            },
        ],
    }
    out_wav = work_dir / "voice_master.wav"
    out_timings = work_dir / "timings.json"
    meta = vieneu_tts_worker.synthesize_spec_to_master(
        good_spec,
        out_wav=out_wav,
        out_timings=out_timings,
        precision="int8",
        tmp_dir=custom_tmp,
        cache_dir=custom_cache,
        vieneu_cls=FakeVieneu,
        repo_root=REPO_ROOT,
    )
    assert meta["precision_used"] == "fp32"
    assert meta["sample_rate"] == 48000
    assert len(calls) == 3
    assert all(c["denoise"] is True and c["ref_audio"].endswith("vi_male_nhat_phong_24kHz.wav") for c in calls)

    tm = json.loads(out_timings.read_text(encoding="utf-8"))
    assert tm["lead_in"] == 0.20 and tm["intra"] == 0.28 and tm["inter"] == 0.50 and tm["tail"] == 1.40

    qa_audio_json = work_dir / "qa_audio.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "qa.py"),
            "audio",
            str(out_wav),
            "--sr",
            "48000",
            "--channels",
            "1",
            "--lufs",
            "-14",
            "--lufs-tol",
            "1.0",
            "--out",
            str(qa_audio_json),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(qa_audio_json.read_text(encoding="utf-8"))["pass"] is True

    # Test --benchmark CLI entrypoint using an isolated fake `vieneu` package
    fake_pkg_dir = work_dir / "fake_vieneu_pkg"
    fake_pkg_dir.mkdir(parents=True, exist_ok=True)
    (fake_pkg_dir / "vieneu.py").write_text(
        "import numpy as np\n"
        "class Vieneu:\n"
        "    sample_rate = 48000\n"
        "    def __init__(self, precision='int8', **kw):\n"
        "        self.precision = precision\n"
        "    def infer(self, text, ref_audio='', denoise=True):\n"
        "        t = np.linspace(0.0, 1.5, int(1.5 * 48000), endpoint=False)\n"
        "        return (0.18 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg_dir}{os.pathsep}{SCRIPTS_DIR}"
    env["TMPDIR"] = str(custom_tmp)
    env["VIENEU_CACHE_DIR"] = str(custom_cache)
    bench_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "vieneu_tts_worker.py"),
            "--benchmark",
            "--out-wav",
            str(work_dir / "bench.wav"),
            "--out-timings",
            str(work_dir / "bench_timings.json"),
            "--tmp-dir",
            str(custom_tmp),
            "--cache-dir",
            str(custom_cache),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    bench_res = json.loads(bench_proc.stdout)
    for k in ("load_sec", "infer_sec", "wall_sec", "audio_sec", "rtf", "peak_rss_mib", "sample_rate"):
        assert k in bench_res, f"Missing benchmark metric {k}"
    assert bench_res["sample_rate"] == 48000 and bench_res["precision_used"] == "int8"
    print("PASS test_vieneu_tts_worker")


def test_vm_render_reel_all_pillars_and_e2e(work_dir: Path) -> None:
    # Synthetic product bag thumbnail for price_table test
    thumb_png = work_dir / "bag_thumb.png"
    im_th = Image.new("RGBA", (120, 140), (255, 255, 255, 255))
    im_th.save(thumb_png)

    assets = vm_render_reel.AssetPack(template_dir=REPO_ROOT / "templates" / "nw_reel_v2", work_dir=work_dir)

    # 1. Verify ALL 8 template pillars resolve cleanly & render all 17 slide types across 4 themes
    all_slides_sample = [
        {"type": "hero", "kicker": "Hero", "headline": "Bản tin", "highlight": "Thị trường", "sub": "Tóm tắt", "chips": [{"name": "Urê", "trend": "up"}, {"name": "DAP", "trend": "down"}], "parts": [{"display": "Urê tăng và DAP giảm.", "tts": "U rê tăng và đê a pê giảm."}]},
        {"type": "press_cutout", "kicker": "Điểm báo", "headline": "Tin mới", "publisher": "Báo Đầu Tư", "pub_date": "12/11", "article_title": "Giá cước biến động", "quote": "Thị trường giữ nhịp ổn định", "bullets": [{"icon": "▸", "text": "Tuyến Á Âu ổn định"}], "parts": [{"display": "Tin mới.", "tts": "Tin mới."}]},
        {"type": "price_table", "kicker": "Bảng giá", "headline": "Urê", "highlight": "đi ngang", "table_title": "Tây Nam Bộ", "unit": "đồng / bao", "rows": [{"name": "Urê Cà Mau", "brand": "Cà Mau", "price": "620K", "trend": "flat", "thumb_url": str(thumb_png)}], "parts": [{"display": "Urê Cà Mau.", "tts": "U rê Cà Mau."}]},
        {"type": "freight_chart", "kicker": "Cước biển", "headline": "Chỉ số", "chart_title": "Tuyến chính", "unit": "USD/FEU", "bars": [{"route": "HCM - EU", "rate": "2400", "pct": 80, "trend": "up"}], "parts": [{"display": "Tuyến chính.", "tts": "Tuyến chính."}]},
        {"type": "bar_ranking", "kicker": "Xếp hạng", "headline": "Top cảng", "chart_title": "Sản lượng", "unit": "TEU", "bars": [{"route": "Cái Mép", "rate": "8.4M", "pct": 90, "trend": "up"}], "parts": [{"display": "Cái Mép dẫn đầu.", "tts": "Cái Mép dẫn đầu."}]},
        {"type": "versus", "kicker": "So sánh", "headline": "Hai kịch bản", "left_tag": "A", "left_title": "FOB", "left_items": [{"text": "Chủ động tàu"}], "right_tag": "B", "right_title": "CIF", "right_items": [{"text": "Gọn thủ tục"}], "verdict": "Chọn linh hoạt theo lô hàng", "parts": [{"display": "So sánh hai kịch bản.", "tts": "So sánh hai kịch bản."}]},
        {"type": "timeline", "kicker": "Lộ trình", "headline": "Các mốc", "events": [{"time": "Tuần 1", "title": "Chốt tàu"}, {"time": "Tuần 2", "title": "Thông quan"}], "parts": [{"display": "Lộ trình tuần một tuần hai.", "tts": "Lộ trình tuần một tuần hai."}]},
        {"type": "quote_alert", "kicker": "Cảnh báo", "headline": "Lưu ý", "org": "Hải quan", "alert_level": "KHẨN", "quote": "Kiểm tra kỹ chứng từ xuất xứ.", "speaker": "Chuyên gia", "impact": "Giảm rủi ro chậm thông quan", "parts": [{"display": "Kiểm tra kỹ chứng từ.", "tts": "Kiểm tra kỹ chứng từ."}]},
        {"type": "container_2d_spec", "kicker": "Thông số 2D", "headline": "Container", "highlight": "40'HC", "container_type": "40' HIGH CUBE", "dims": {"length": "12.03m", "height": "2.69m"}, "specs": [{"label": "Thể tích", "value": "76.4 m3", "note": "Tối ưu hàng nhẹ"}], "parts": [{"display": "Thể tích bảy mươi sáu mét khối.", "tts": "Thể tích bảy mươi sáu mét khối."}]},
        {"type": "incoterm_flow_2d", "kicker": "Incoterms 2D", "headline": "Chuyển giao", "highlight": "rủi ro", "incoterm": "CIF 2020", "stages": [{"code": "EXW", "title": "Kho xuất", "owner": "BÁN"}, {"code": "FOB", "title": "Qua lan can", "owner": "MUA"}], "parts": [{"display": "Chuyển giao rủi ro tại cảng xếp.", "tts": "Chuyển giao rủi ro tại cảng xếp."}]},
        {"type": "customs_flow_schema", "kicker": "Phân luồng", "headline": "Quy trình", "highlight": "thông quan", "nodes": [{"code": "LUỒNG XANH", "title": "Miễn kiểm tra", "note": "Thông quan nhanh"}, {"code": "LUỒNG VÀNG", "title": "Kiểm hồ sơ", "note": "Đối chiếu chứng từ"}], "parts": [{"display": "Luồng xanh thông quan nhanh.", "tts": "Luồng xanh thông quan nhanh."}]},
        {"type": "roi_comparison_2d", "kicker": "Hiệu quả ROI", "headline": "Tiết kiệm", "highlight": "22% chi phí", "roi_pct": "-22% CHI PHÍ LOGISTICS", "metrics": [{"label": "Thời gian quay vòng", "before": "7 ngày", "after": "4 ngày", "delta": "-43%"}], "parts": [{"display": "Giảm thời gian quay vòng.", "tts": "Giảm thời gian quay vòng."}]},
        {"type": "hud_field_checklist", "kicker": "Hiện trường", "headline": "Kiểm tra", "highlight": "an toàn", "hud_code": "HUD OPS v3.1", "checks": [{"text": "Kiểm tra kẹp chì niêm phong", "status": "VERIFIED", "note": "Đủ biên bản"}], "parts": [{"display": "Kiểm tra kẹp chì niêm phong.", "tts": "Kiểm tra kẹp chì niêm phong."}]},
        {"type": "stats", "kicker": "Số liệu", "headline": "Chỉ số", "stats": [{"label": "Sản lượng", "value": "803", "unit": "USD/tấn", "delta": "▲ 0,3%", "dir": "up"}], "parts": [{"display": "Tám trăm lẻ ba đô la.", "tts": "Tám trăm lẻ ba đô la."}]},
        {"type": "bullets", "kicker": "Điểm chính", "headline": "Tóm tắt", "bullets": [{"icon": "▸", "text": "Kịp tiến độ xuất hàng"}], "parts": [{"display": "Kịp tiến độ xuất hàng.", "tts": "Kịp tiến độ xuất hàng."}]},
        {"type": "steps", "kicker": "Giải pháp", "headline": "Ba bước", "steps": [{"title": "Đặt chỗ sớm", "note": "Trước hai tuần"}], "parts": [{"display": "Đặt chỗ sớm trước hai tuần.", "tts": "Đặt chỗ sớm trước hai tuần."}]},
        {"type": "cta", "tagline": "Theo dõi NEWWAY Logistics", "note": "Thông tin tham khảo", "parts": [{"display": "Theo dõi ngay.", "tts": "Theo dõi ngay."}]},
    ]
    assert [s["type"] for s in all_slides_sample] == list(vm_render_reel.SLIDE_TYPES)

    themes_list = list(vm_render_reel.THEMES.keys())
    pillars_list = list(vm_render_reel.TEMPLATE_PILLARS.keys())

    # Canonical 1:1 05_TEMPLATES pillar assertions + prefix alias fallbacks + BGM resolution
    expected_pillars = {
        "TPL_01_NEWS_INSIGHT": {"mode": "video_broll", "theme": "market_orange", "bgm": "news_cnn"},
        "TPL_02_FERTILISER_NEWS": {"mode": "video_broll", "theme": "emerald_growth", "bgm": "market_pulse"},
        "TPL_03_LOGISTICS_INSIGHT": {"mode": "video_broll", "theme": "market_orange", "bgm": "news_cnn"},
        "TPL_04_LOGISTICS_KNOWLEDGE_2D": {"mode": "blueprint_2d", "theme": "market_orange", "bgm": "news_cnn"},
        "TPL_05_TRADE_KNOWLEDGE_2D": {"mode": "blueprint_2d", "theme": "macro_gold", "bgm": "news_cnn"},
        "TPL_06_CUSTOMS_LEGAL_2D": {"mode": "blueprint_2d", "theme": "breaking_red", "bgm": "breaking_news"},
        "TPL_07_CASE_STUDY_ROI_2D": {"mode": "blueprint_2d", "theme": "emerald_growth", "bgm": "market_pulse"},
        "TPL_08_FIELD_OPS_CAPABILITY": {"mode": "blueprint_2d", "theme": "market_orange", "bgm": "news_cnn"},
    }
    assert vm_render_reel.TEMPLATE_PILLARS == expected_pillars, vm_render_reel.TEMPLATE_PILLARS

    legacy_aliases = {
        "TPL_04_LEGACY_ALIAS": "TPL_04_LOGISTICS_KNOWLEDGE_2D",
        "TPL_05_INCOTERMS_GUIDE_2D": "TPL_05_TRADE_KNOWLEDGE_2D",
        "TPL_06_LEGACY_ALIAS": "TPL_06_CUSTOMS_LEGAL_2D",
        "TPL_07_ROI_CASE_STUDY_2D": "TPL_07_CASE_STUDY_ROI_2D",
        "TPL_08_FIELD_CUSTOM": "TPL_08_FIELD_OPS_CAPABILITY",
    }
    for alias_id, canonical_id in legacy_aliases.items():
        resolved_id, resolved_meta = vm_render_reel.resolve_template_pillar({"template_id": alias_id})
        assert resolved_id == canonical_id, (alias_id, resolved_id, canonical_id)
        assert resolved_meta == expected_pillars[canonical_id]

    assert vm_render_reel.resolve_bgm_path({"template_id": "TPL_06_CUSTOMS_LEGAL_2D", "title": "Quy định"}, repo_root=REPO_ROOT)[0] == "breaking_news"
    assert vm_render_reel.resolve_bgm_path({"template_id": "TPL_07_CASE_STUDY_ROI_2D", "title": "Hiệu quả"}, repo_root=REPO_ROOT)[0] == "market_pulse"
    for tpl_cnn in ("TPL_04_LOGISTICS_KNOWLEDGE_2D", "TPL_05_TRADE_KNOWLEDGE_2D", "TPL_08_FIELD_OPS_CAPABILITY"):
        assert vm_render_reel.resolve_bgm_path({"template_id": tpl_cnn, "title": "Hướng dẫn"}, repo_root=REPO_ROOT)[0] == "news_cnn"

    for idx, slide in enumerate(all_slides_sample):
        th = themes_list[idx % len(themes_list)]
        tpl = pillars_list[idx % len(pillars_list)]
        spec_one = {
            "schema": "nw-reel-v2",
            "reel_id": f"SYN_{idx}",
            "template_id": tpl,
            "theme": th,
            "source_note": "Nguồn tham khảo NEWWAY",
            "slides": [slide],
        }
        img = vm_render_reel.render_slide_frame(
            spec_one,
            0,
            active_focus_idx=0,
            progress01=(idx + 1) / len(all_slides_sample),
            assets=assets,
            follow_on=(slide["type"] == "cta"),
        )
        assert img.size == (1080, 1920) and img.mode == "RGB"
        assert img.getextrema() != ((0, 0), (0, 0), (0, 0))

    # 2. Monotonic highlight schedule test
    mono_sched = vm_render_reel.compute_slide_schedule(
        all_slides_sample[0],
        {
            "start_s": 0.2,
            "end_s": 4.2,
            "parts": [
                {"start_s": 0.2, "speech_end_s": 1.8, "end_s": 2.1, "display": "Urê tăng và DAP giảm."},
                {"start_s": 2.1, "speech_end_s": 3.7, "end_s": 4.2, "display": "Thị trường giữ nhịp."},
            ],
        },
    )
    assert len(mono_sched) == 2 and mono_sched[1] >= mono_sched[0] + 0.35

    # 3. End-to-End 2-slide 1080x1920 @ 30fps MP4 render + QA Grid + Thumb + qa.py + MAX_USES=1
    broll_1 = work_dir / "e2e_broll_1.mp4"
    broll_2 = work_dir / "e2e_broll_2.mp4"
    _make_synthetic_broll(broll_1, "0x0a2e4a", duration_s=3.2)
    _make_synthetic_broll(broll_2, "0x0c3b2e", duration_s=3.2)

    reg_path = work_dir / "E2E_MEDIA_REGISTRY.json"
    reg_path.write_text(json.dumps(broll_registry.create_empty_registry()), encoding="utf-8")

    e2e_spec = {
        "schema": "nw-reel-v2",
        "reel_id": "VM_E2E_01",
        "template_id": "TPL_02_FERTILISER_NEWS",
        "bgm_mood": "market_pulse",
        "source_note": "Nguồn kiểm thử nội bộ NEWWAY · Giá tham khảo",
        "slides": [
            {
                "type": "price_table",
                "bg": "bulk_deck_bags",
                "bg_video": str(broll_1),
                "kicker": "Hải Phòng",
                "headline": "Urê",
                "highlight": "ổn định",
                "table_title": "Kho trung chuyển",
                "unit": "đồng / bao",
                "rows": [
                    {"name": "Urê Cà Mau", "brand": "Cà Mau", "price": "620K", "trend": "flat", "thumb_url": str(thumb_png)},
                    {"name": "Urê Phú Mỹ", "brand": "Phú Mỹ", "price": "610K", "trend": "flat", "thumb_url": str(thumb_png)},
                ],
                "parts": [
                    {"display": "Tại Hải Phòng, Urê Cà Mau sáu trăm hai mươi ngàn.", "tts": "Tại Hải Phòng, U rê Cà Mau sáu trăm hai mươi ngàn."},
                    {"display": "Urê Phú Mỹ đi ngang tuần này.", "tts": "U rê Phú Mỹ đi ngang tuần này."},
                ],
            },
            {
                "type": "cta",
                "bg": "port_cranes_sunset",
                "bg_video": str(broll_2),
                "tagline": "Vận tải đa phương thức NEWWAY Logistics",
                "note": "Giá mang tính tham khảo",
                "parts": [
                    {"display": "Theo dõi New Way Logistics!", "tts": "Theo dõi New Way Logistics ngay hôm nay!"},
                ],
            },
        ],
    }

    class E2EFakeVieneu:
        sample_rate = 48000

        def __init__(self, precision: str = "int8", **kw: Any) -> None:
            self.precision = precision

        def infer(self, text: str, ref_audio: str = "", denoise: bool = True) -> np.ndarray:
            return _make_speech_like_wave(len(text), duration_s=1.4, sr=48000)

    voice_wav = work_dir / "e2e_voice.wav"
    timings_json = work_dir / "e2e_timings.json"
    vieneu_tts_worker.synthesize_spec_to_master(
        e2e_spec,
        out_wav=voice_wav,
        out_timings=timings_json,
        tmp_dir=work_dir / "tts_tmp",
        cache_dir=work_dir / "tts_cache",
        vieneu_cls=E2EFakeVieneu,
        repo_root=REPO_ROOT,
    )
    timings = json.loads(timings_json.read_text(encoding="utf-8"))

    out_dir = work_dir / "e2e_out"
    manifest = vm_render_reel.render_reel_vm(
        e2e_spec,
        timings,
        voice_wav,
        out_dir,
        registry_path=reg_path,
        tmp_dir=work_dir / "render_tmp",
        repo_root=REPO_ROOT,
    )
    assert manifest["browser_engine"] == "none"
    assert manifest["qa"]["pass"] is True, manifest["qa"]
    assert manifest["peak_rss_mib"] < 400.0, f"Peak RSS too high: {manifest['peak_rss_mib']}"

    mp4_p = Path(manifest["artifacts"]["mp4"]["path"])
    grid_p = Path(manifest["artifacts"]["qa_grid"]["path"])
    thumb_p = Path(manifest["artifacts"]["thumb"]["path"])
    assert mp4_p.is_file() and mp4_p.stat().st_size > 10000
    assert Image.open(grid_p).size == (1080, 1920)
    assert Image.open(thumb_p).size == (1080, 1920)
    assert len(manifest["media_lifecycle_rows"]) == 2

    # Second render reusing exact same B-roll MUST fail closed!
    try:
        vm_render_reel.render_reel_vm(
            e2e_spec,
            timings,
            voice_wav,
            work_dir / "e2e_out_2",
            registry_path=reg_path,
            tmp_dir=work_dir / "render_tmp",
            repo_root=REPO_ROOT,
        )
        raise AssertionError("Expected MAX_USES=1 RegistryConflictError on B-roll reuse")
    except broll_registry.RegistryConflictError:
        pass

    print(
        f"PASS test_vm_render_reel_all_pillars_and_e2e: dur={manifest['duration_s']}s "
        f"rss={manifest['peak_rss_mib']}MiB render={manifest['render_sec']}s"
    )


def test_workflows_ssot() -> None:
    nw_wf = (REPO_ROOT / ".github" / "workflows" / "nw-reel-v2.yml").read_text(encoding="utf-8")
    ci_wf = (REPO_ROOT / ".github" / "workflows" / "ci-lint-opsec.yml").read_text(encoding="utf-8")
    assert "repository_dispatch" not in nw_wf
    assert "workflow_dispatch" in nw_wf
    assert "Code & Templates SSOT" in nw_wf
    assert "test_vm_pipeline.py" in ci_wf and "pull_request" in ci_wf
    print("PASS test_workflows_ssot")


def main() -> None:
    base_dir = _make_test_base_dir()
    with tempfile.TemporaryDirectory(prefix="vm_suite_", dir=str(base_dir)) as td:
        work_dir = Path(td)
        test_py_compile()
        test_broadcast_v31_restored()
        test_vn_tts_guard()
        test_broll_registry_fail_closed(work_dir)
        test_vieneu_tts_worker(work_dir)
        test_vm_render_reel_all_pillars_and_e2e(work_dir)
        test_workflows_ssot()
    print("ALL_VM_PIPELINE_TESTS_PASS")


if __name__ == "__main__":
    main()
