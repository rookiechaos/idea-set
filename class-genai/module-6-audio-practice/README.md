# Module 6 — 音声生成 実習 (5h)

TTS と音楽/SFX を Python から実装する実習モジュール。

---

## 構成

| サブモジュール | 内容 | 時間 | フォルダ |
|-------------|------|------|---------|
| 6a | TTS (ElevenLabs / Minimax / VOICEVOX) | 2.5h | `6a-tts/` |
| 6b | 音楽 & SFX (Suno / ACE-Step / ElevenLabs SFX) | 2.5h | `6b-music-sfx/` |

---

## 共通ゴール

- 同じナレーション台本を 3 ツールで生成し、品質差を体感する
- 30 秒動画用に BGM + ナレーション + SFX の 3 点セットを作る
- ffmpeg で音量バランスを整えたファイルを書き出す

---

## フォルダ構成

```
module-6-audio-practice/
├── 6a-tts/
│   ├── script.txt              ← 共通の練習台本
│   ├── elevenlabs_tts.py
│   ├── minimax_tts.py
│   ├── voicevox_local.py
│   └── output/
│       ├── elevenlabs_out.mp3
│       ├── minimax_out.mp3
│       └── voicevox_out.wav
├── 6b-music-sfx/
│   ├── suno_music.py
│   ├── elevenlabs_sfx.py
│   ├── mix_audio.py            ← ffmpeg でミックス
│   └── output/
│       ├── bgm.mp3
│       ├── sfx_*.mp3
│       └── final_mix.mp3
└── README.md
```

詳細は各サブモジュールの README を参照してください。

- [6a — TTS 実習](6a-tts/README.md)
- [6b — 音楽 & SFX 実習](6b-music-sfx/README.md)
