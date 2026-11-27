# Broadcast BGM Library (NEWWAY Media Engine v3.0)

All background music beds in this directory are royalty-free commercial tracks licensed under the **Mixkit Stock Music Free License** (https://mixkit.co/license/#musicFree) — zero vocals, cleared for YouTube, TikTok, Reels, social broadcasts, and commercial advertising without attribution restrictions.

| Mood ID | File | Source Track | Best Use |
|---|---|---|---|
| `news_cnn` | `news_cnn.mp3` | Mixkit #744 (*Digital Clouds*) | Daily maritime, port infrastructure, macro logistics news bulletins (CNN/BBC/Bloomberg newsroom underscore) |
| `market_pulse` | `market_pulse.mp3` | Mixkit #702 (*Modern Tech Pulse*) | Fertilizer, agri-commodity, freight index & price table updates |
| `breaking_news` | `breaking_news.mp3` | Mixkit #720 (*Newsroom Alert Pulse*) | Breaking tariffs, customs law changes, urgent supply-chain risk alerts |

Mixing standard in `.github/workflows/nw-reel-v2.yml`:
- Voiceover vocal pocket EQ carve (`highpass 65Hz`, `lowpass 9kHz`, `-4.5dB @ 1.6kHz`, `-3.0dB @ 3.2kHz`)
- Broadcast sidechain compression ducked cleanly under Nhất Phong voiceover (`-23` to `-25 dB` under voice, breathing up during slide transitions & CTA tail)
- Final integrated loudness locked to `-14.0 LUFS` (`TP <= -1.5 dBTP`, AAC 192 kbps 48kHz stereo).
