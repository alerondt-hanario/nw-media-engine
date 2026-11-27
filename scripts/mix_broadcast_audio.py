#!/usr/bin/env python3
"""Broadcast-grade CNN/BBC newsroom audio mixer for NEWWAY Media Engine v3.1.

Gain-staged broadcast mixing pipeline:
1. Voice input (`voice_24k.wav`, already -14 LUFS) -> 48kHz stereo.
2. BGM input (Mixkit stock MP3) -> trimmed/looped to duration + gentle vocal-pocket EQ
   (HPF 60Hz, LPF 10.5kHz, -2.5dB @ 2.2kHz) FIRST, then loudness-leveled POST-EQ to -14 LUFS
   baseline so EVERY soundtrack (`news_cnn`, `market_pulse`, `breaking_news`) achieves the exact
   same vivid, clearly audible broadcast presence (never faint like uncompensated mid-heavy beds).
3. BGM attenuated to -10.5 dB below voice during pauses/CTA, then gently sidechain-ducked under
   speech (~-13 to -14 dB below voice — crisp, engaging CNBC/Bloomberg/CNN newsroom presence).
4. Smooth 0.35s fade-in and 1.25s broadcast fade-out.
5. Final two-pass EBU R128 loudnorm locked to -14.0 LUFS (TP <= -1.5 dBTP).
"""
import argparse
import json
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


def mix_broadcast(voice_wav: Path, bgm_path: Path | None, duration_s: float, out_wav: Path,
                  target_lufs: float = -14.0, bgm_rel_db: float = -10.5) -> dict:
    dur = max(1.0, float(duration_s))
    fade_out_dur = min(1.25, max(0.4, dur * 0.12))
    fade_out_st = max(0.0, round(dur - fade_out_dur, 3))

    with tempfile.TemporaryDirectory(prefix="nw_mix_") as td:
        td_p = Path(td)
        raw_mix = td_p / "mix_raw.wav"

        if bgm_path and bgm_path.exists():
            # Step 1: Loop/trim BGM + apply gentle vocal-pocket EQ + subtle broadcast compression
            # BEFORE measuring loudness, so every BGM mood lands at identical perceived loudness!
            bgm_eq = td_p / "bgm_eq.wav"
            run([
                "ffmpeg", "-hide_banner", "-y",
                "-stream_loop", "-1", "-i", str(bgm_path),
                "-t", f"{dur:.3f}",
                "-af", "aresample=48000,aformat=channel_layouts=stereo,highpass=f=60,lowpass=f=10500,equalizer=f=2200:t=q:w=1.4:g=-2.5,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=2",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(bgm_eq),
            ])
            bm = measure_loudnorm(bgm_eq, target_lufs=target_lufs)
            bgm_gain_adj = round(target_lufs - float(bm["input_i"]) + bgm_rel_db, 2)

            # Step 2: Gentle broadcast sidechain ducking under -14 LUFS voice (keeps soundtrack vivid!)
            fc = (
                f"[0:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{dur:.3f},asetpts=N/SR/TB,asplit=2[v_main][v_sc];"
                f"[1:a]volume={bgm_gain_adj}dB,asetpts=N/SR/TB[bgm_lvl];"
                f"[bgm_lvl][v_sc]sidechaincompress=threshold=0.045:ratio=2.4:attack=25:release=360:makeup=1[bgm_sc];"
                f"[bgm_sc]afade=t=in:st=0:d=0.35,afade=t=out:st={fade_out_st:.3f}:d={fade_out_dur:.3f}[bgm_fin];"
                f"[v_main][bgm_fin]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.94[mix]"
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
                "-af", f"aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{dur:.3f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(raw_mix),
            ])

        # Step 3: Two-pass EBU R128 loudnorm locked to -14.0 LUFS / TP <= -1.5 dBTP
        m = measure_loudnorm(raw_mix, target_lufs=target_lufs)
        af2 = (
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
            f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
            f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
            f"offset={m['target_offset']}:linear=true"
        )
        run([
            "ffmpeg", "-hide_banner", "-y", "-i", str(raw_mix),
            "-af", af2, "-t", f"{dur:.3f}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ])

    return {
        "out_wav": str(out_wav),
        "bgm_used": str(bgm_path) if (bgm_path and bgm_path.exists()) else None,
        "bgm_gain_adj_db": bgm_gain_adj,
        "duration_s": round(dur, 3),
        "target_lufs": target_lufs,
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
