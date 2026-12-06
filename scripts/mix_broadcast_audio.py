#!/usr/bin/env python3
"""Broadcast-grade CNN/BBC newsroom audio mixer for NEWWAY Media Engine v3.1.

Gain-staged broadcast mixing pipeline:
1. Voice input (`voice_24k.wav` / `voice_48k.wav`) -> 48kHz stereo, calibrated to `-14.0 LUFS`
   so sidechain detection and BGM relative gain remain consistent.
2. BGM input (Mixkit stock MP3) -> trailing digital silence probed & stripped before finite
   48kHz WAV looping (avoiding MP3 `start_time` / loop EOF shortfalls), then gentle vocal-pocket EQ
   (HPF 60Hz, LPF 10.5kHz, -2.5dB @ 2.2kHz) + subtle compression FIRST, and loudness-leveled
   POST-EQ to -14 LUFS baseline so EVERY soundtrack (`news_cnn`, `market_pulse`, `breaking_news`)
   achieves the exact same vivid, clearly audible broadcast presence.
3. BGM attenuated to -10.5 dB below voice during pauses/CTA, then gently sidechain-ducked under
   speech (~-13 to -14 dB below voice) with a sidechain-only hold crossfade into fade-out to
   prevent post-speech compressor release swell.
4. Smooth Broadcast v3.1 fades applied strictly to BGM: `fade_in_s = min(1.8, max(0.6, dur * 0.10))`
   (`curve=qua`) and `fade_out_s = min(2.8, max(1.2, dur * 0.14))` (`curve=hsin`) to exact EOF.
5. Pure linear EBU R128 mastering (`-14.0 LUFS`) with 4x-oversampled true-peak ceiling
   (`TP <= -1.5 dBTP`) locked to exact `dur` without dynamic-mode PTS truncation.
"""
import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-800:]}")
    return proc


def measure_loudnorm(wav_path: Path, target_lufs: float = -14.0) -> dict:
    p = run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(wav_path),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ])
    s_idx = p.stderr.rfind("{")
    e_idx = p.stderr.rfind("}")
    if s_idx < 0 or e_idx <= s_idx:
        raise RuntimeError("Failed to parse loudnorm stats")
    return json.loads(p.stderr[s_idx:e_idx + 1])


def _measure_ebur128(wav_path: Path) -> tuple[float | None, float | None]:
    """Measure integrated LUFS and True Peak (dBTP) via FFmpeg ebur128 summary."""
    p = run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(wav_path),
        "-filter_complex", "ebur128=peak=true", "-f", "null", "-",
    ])
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i_match = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    tp_match = re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail)
    return (
        float(i_match.group(1)) if i_match else None,
        float(tp_match.group(1)) if tp_match else None,
    )


def _probe_bgm_active_end(bgm_path: Path) -> float:
    """Return duration before trailing digital silence so loops never hit -120 dBFS gaps."""
    pr = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nk=1:nw=1", str(bgm_path),
    ])
    src_dur = float(pr.stdout.strip())
    sd = run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(bgm_path),
        "-af", "silencedetect=n=-50dB:d=0.25", "-f", "null", "-",
    ])
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", sd.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", sd.stderr)]
    active_end = src_dur
    if starts:
        last_st = starts[-1]
        if len(ends) < len(starts) or (ends and abs(ends[-1] - src_dur) < 0.25):
            if last_st > 5.0:
                active_end = max(5.0, last_st - 0.05)
    return active_end


def compute_fade_params(duration_s: float) -> tuple[float, float, float]:
    """Compute safely clamped Broadcast v3.1 `(fade_in_s, fade_out_s, fade_out_st)`."""
    dur = max(1.0, float(duration_s))
    fade_in_s = round(min(1.8, max(0.6, dur * 0.10)), 3)
    fade_out_s = round(min(2.8, max(1.2, dur * 0.14)), 3)
    if fade_in_s + fade_out_s > dur * 0.85:
        scale = (dur * 0.85) / (fade_in_s + fade_out_s)
        fade_in_s = round(max(0.2, fade_in_s * scale), 3)
        fade_out_s = round(max(0.3, fade_out_s * scale), 3)
    fade_out_st = max(0.0, round(dur - fade_out_s, 3))
    return fade_in_s, fade_out_s, fade_out_st


def mix_broadcast(voice_wav: Path, bgm_path: Path | None, duration_s: float, out_wav: Path,
                  target_lufs: float = -14.0, bgm_rel_db: float = -10.5) -> dict:
    dur = max(1.0, float(duration_s))
    fade_in_s, fade_out_s, fade_out_st = compute_fade_params(dur)
    fade_in_curve = "qua"
    fade_out_curve = "hsin"
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nw_mix_") as td:
        td_p = Path(td)
        raw_mix = td_p / "mix_raw.wav"

        if bgm_path and bgm_path.exists():
            vm = measure_loudnorm(voice_wav, target_lufs=target_lufs)
            v_in_i = float(vm["input_i"])
            voice_pre_db = (
                round(max(-24.0, min(24.0, target_lufs - v_in_i)), 2)
                if (math.isfinite(v_in_i) and v_in_i > -60.0)
                else 0.0
            )

            # Step 1: Strip trailing silence & decode single clean active 48kHz stereo BGM bed,
            # apply gentle vocal-pocket EQ + subtle compression, then loop/trim to exact `dur`.
            active_end = _probe_bgm_active_end(bgm_path)
            bgm_clean = td_p / "bgm_clean.wav"
            clean_dur = min(active_end, dur + 0.5)
            run([
                "ffmpeg", "-hide_banner", "-y",
                "-i", str(bgm_path),
                "-af", (
                    f"aresample=48000,aformat=channel_layouts=stereo,asetpts=N/SR/TB,"
                    f"atrim=0:{clean_dur:.6f},asetpts=N/SR/TB,"
                    f"highpass=f=60,lowpass=f=10500,equalizer=f=2200:t=q:w=1.4:g=-2.5,"
                    f"acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=2"
                ),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(bgm_clean),
            ])
            bgm_eq = td_p / "bgm_eq.wav"
            if dur <= clean_dur - 0.05:
                run([
                    "ffmpeg", "-hide_banner", "-y",
                    "-i", str(bgm_clean),
                    "-af", f"apad,atrim=0:{dur:.6f},asetpts=N/SR/TB",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(bgm_eq),
                ])
            else:
                loop_n = max(1, int(math.ceil((dur + 1.0) / max(1.0, active_end))) - 1)
                run([
                    "ffmpeg", "-hide_banner", "-y",
                    "-stream_loop", str(loop_n), "-i", str(bgm_clean),
                    "-af", f"apad,atrim=0:{dur:.6f},asetpts=N/SR/TB",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(bgm_eq),
                ])
            bm = measure_loudnorm(bgm_eq, target_lufs=target_lufs)
            bgm_gain_adj = round(target_lufs - float(bm["input_i"]) + bgm_rel_db, 2)

            # Step 2: Gentle broadcast sidechain ducking + sidechain hold crossfade into fade-out
            # (`[sc_hold]` feeds ONLY `[v_sc]`, never `[v_main]`; fades apply ONLY to `[bgm_sc]`).
            sc_xfade = round(max(0.05, min(0.25, fade_out_s * 0.25)), 3)
            fc = (
                f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume={voice_pre_db}dB,"
                f"apad,atrim=0:{dur:.6f},asetpts=N/SR/TB,asplit=2[v_main][v_sc_raw];"
                f"[v_sc_raw]afade=t=out:st={fade_out_st:.3f}:d={sc_xfade:.3f}:curve=hsin[v_sc_out];"
                f"sine=frequency=1000:sample_rate=48000:duration={dur:.6f},aformat=channel_layouts=stereo,volume=0.220,"
                f"atrim=0:{dur:.6f},asetpts=N/SR/TB,"
                f"volume='if(lt(t,{fade_out_st:.3f}),0,if(lt(t,{fade_out_st + sc_xfade:.3f}),(t-{fade_out_st:.3f})/{sc_xfade:.3f},1))':eval=frame[sc_hold];"
                f"[v_sc_out][sc_hold]amix=inputs=2:duration=first:normalize=0[v_sc];"
                f"[1:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{dur:.6f},asetpts=N/SR/TB,volume={bgm_gain_adj}dB[bgm_lvl];"
                f"[bgm_lvl][v_sc]sidechaincompress=threshold=0.045:ratio=2.4:attack=25:release=360:makeup=1[bgm_sc];"
                f"[bgm_sc]afade=t=in:st=0:d={fade_in_s:.3f}:curve={fade_in_curve},"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_s:.3f}:curve={fade_out_curve}[bgm_fin];"
                f"[v_main][bgm_fin]amix=inputs=2:duration=first:normalize=0[mix]"
            )
            run([
                "ffmpeg", "-hide_banner", "-y",
                "-i", str(voice_wav),
                "-i", str(bgm_eq),
                "-filter_complex", fc,
                "-map", "[mix]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(raw_mix),
            ])
        else:
            bgm_gain_adj = 0.0
            run([
                "ffmpeg", "-hide_banner", "-y",
                "-i", str(voice_wav),
                "-af", f"aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{dur:.6f},asetpts=N/SR/TB",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(raw_mix),
            ])

        # Step 3: Pure linear EBU R128 mastering + 4x-oversampled true-peak ceiling (-1.5 dBTP)
        # Avoids loudnorm dynamic-mode pumping on fade tails and 192kHz PTS truncation.
        m = measure_loudnorm(raw_mix, target_lufs=target_lufs)
        in_i = float(m["input_i"])
        gain_db = (
            max(-24.0, min(24.0, target_lufs - in_i))
            if (math.isfinite(in_i) and in_i > -60.0)
            else 0.0
        )

        def _apply_master(src: Path, dst: Path, g_db: float) -> None:
            run([
                "ffmpeg", "-hide_banner", "-y", "-i", str(src),
                "-af", (
                    f"volume={g_db:.3f}dB,"
                    f"aresample=192000,alimiter=limit=0.83:attack=2:release=40:level=disabled,"
                    f"aresample=48000,asetpts=N/SR/TB,apad,atrim=0:{dur:.6f}"
                ),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(dst),
            ])

        _apply_master(raw_mix, out_wav, gain_db)
        out_lufs, out_tp = _measure_ebur128(out_wav)
        if out_lufs is not None and math.isfinite(out_lufs) and abs(out_lufs - target_lufs) > 0.25:
            adj = max(-6.0, min(6.0, target_lufs - out_lufs))
            _apply_master(raw_mix, out_wav, gain_db + adj)
            out_lufs, out_tp = _measure_ebur128(out_wav)

    return {
        "out_wav": str(out_wav),
        "bgm_used": str(bgm_path) if (bgm_path and bgm_path.exists()) else None,
        "bgm_gain_adj_db": bgm_gain_adj,
        "duration_s": round(dur, 3),
        "fade_in_s": fade_in_s,
        "fade_out_s": fade_out_s,
        "fade_in_curve": fade_in_curve,
        "fade_out_curve": fade_out_curve,
        "target_lufs": target_lufs,
        "output_lufs": out_lufs,
        "output_tp_dbtp": out_tp,
        "pass1_input_i": m.get("input_i"),
        "pass1_input_tp": m.get("input_tp"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True, help="Voice WAV (24kHz mono, -14 LUFS)")
    ap.add_argument("--bgm", default="", help="Optional BGM MP3/WAV path")
    ap.add_argument("--bgm-config", default="", help="Optional bgm_config.json generated by reel_v2.py build")
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--lufs", type=float, default=-14.0)
    ap.add_argument("--bgm-rel-db", type=float, default=-10.5)
    ap.add_argument("--out", required=True, help="Mastered 48kHz stereo WAV output")
    a = ap.parse_args()

    bgm_file = Path(a.bgm) if a.bgm else None
    if not bgm_file and a.bgm_config and Path(a.bgm_config).exists():
        cfg = json.loads(Path(a.bgm_config).read_text(encoding="utf-8"))
        if cfg.get("bgm_enabled") and cfg.get("bgm_path"):
            bgm_file = Path(cfg["bgm_path"])

    res = mix_broadcast(Path(a.voice), bgm_file, a.duration, Path(a.out),
                        target_lufs=a.lufs, bgm_rel_db=a.bgm_rel_db)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
