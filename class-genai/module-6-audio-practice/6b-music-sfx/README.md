# 6b. 音楽 & SFX 実習 (2.5h)

## 学習目標

- Suno API で楽曲生成・取得を自動化できる
- ACE-Step を ComfyUI で動かし OSS 音楽生成を体験できる
- ElevenLabs SFX でシーン別効果音を生成できる
- ffmpeg で BGM + ナレーション + SFX を適切なレベルでミックスできる

---

## 6b-1. Suno API (60min) — `suno_music.py`

### API キー取得

Suno の公式 API または互換ラッパーを使います。

```
公式: https://suno.com/developers (2025年時点で API ベータ提供中)
互換ラッパー: https://github.com/gcui-art/suno-api など
```

`.env` に追加:
```
SUNO_API_KEY=your_key
SUNO_BASE_URL=https://api.suno.com/v1  # 公式の場合
```

### コード — `suno_music.py`

```python
# suno_music.py
import os
import time
import requests
from dotenv import load_dotenv
from utils.job_poller import download_file  # Module 4 の utils を再利用

load_dotenv()

API_KEY = os.getenv("SUNO_API_KEY")
BASE_URL = os.getenv("SUNO_BASE_URL", "https://api.suno.com/v1")


def generate_music(
    prompt: str,
    custom_lyrics: str | None = None,
    duration: int = 30,
    output_path: str = "output/bgm.mp3",
) -> str:
    """
    prompt: スタイル指定 (ジャンル・楽器・ムード)
    custom_lyrics: 歌詞 (None の場合は Suno が自動生成)
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "prompt": prompt,
        "make_instrumental": custom_lyrics is None,
        "wait_audio": False,
    }
    if custom_lyrics:
        payload["lyrics"] = custom_lyrics

    # 1. 生成開始
    resp = requests.post(f"{BASE_URL}/generate", headers=headers, json=payload)
    resp.raise_for_status()
    clips = resp.json()
    clip_ids = [clip["id"] for clip in clips]
    print(f"生成開始: clip_ids={clip_ids}")

    # 2. 完了待ち
    deadline = time.time() + 300
    while time.time() < deadline:
        status_resp = requests.get(
            f"{BASE_URL}/get",
            headers=headers,
            params={"ids": ",".join(clip_ids)},
        )
        status_resp.raise_for_status()
        clips_data = status_resp.json()

        all_done = all(c["status"] == "complete" for c in clips_data)
        any_failed = any(c["status"] == "error" for c in clips_data)

        if any_failed:
            raise RuntimeError("Suno 生成エラー")
        if all_done:
            # 最初のクリップをダウンロード
            audio_url = clips_data[0]["audio_url"]
            download_file(audio_url, output_path)
            return output_path

        print(f"  生成中... ({clips_data[0]['status']})")
        time.sleep(10)

    raise TimeoutError("300秒経過しても完了しませんでした")


# 日本語歌詞のサンプル
JAPANESE_LYRICS = """
[Verse 1]
桜の花びら 舞い散る春に
君との思い出 蘇る
あの日の笑顔 忘れられない
ずっと心の中にある

[Chorus]
また会いたいよ
あの日に帰りたい
時間を超えて
君のそばにいたい

[Bridge]
変わっていくものと変わらないもの
大切なのは今この瞬間

[Chorus]
また会いたいよ
あの日に帰りたい
"""


if __name__ == "__main__":
    # インスト (BGM 向け)
    generate_music(
        prompt="lo-fi hip hop, melancholic, piano and rain sounds, 80 BPM, no vocals",
        output_path="output/lofi_bgm.mp3",
    )

    # ボーカル付き J-pop
    generate_music(
        prompt="J-pop, emotional ballad, female vocal, piano and strings, 75 BPM",
        custom_lyrics=JAPANESE_LYRICS,
        output_path="output/jpop_vocal.mp3",
    )
```

### 日本語歌詞のコツ

```
1. セクション名は英語で書く ([Verse], [Chorus], [Bridge])
2. 1行あたり 14〜18 文字程度が歌いやすい
3. 発音がおかしい場合: ひらがなで補助 (例: 夜 → よる)
4. 英語混じりは発音が改善されることがある

発音調整の例:
  "会いたい" → うまく歌わない場合
  "[ai ta i]" とローマ字補助を入れてみる
```

---

## 6b-2. ACE-Step in ComfyUI (30min)

### ACE-Step のインストール

```bash
# ComfyUI Manager → Install via Git URL
# https://github.com/AIFSH/ComfyUI-ACE-Step
```

モデルのダウンロード:
```
Manager → Install Models → ACE-Step-v1.0.safetensors (約 5GB)
配置: ComfyUI/models/ace-step/
```

### ComfyUI ワークフロー — `workflows/acestep_basic.json`

**ノード構成**:
```
[ACE-Step Loader]
    ↓
[ACE-Step Sampler]
    ├── tags (スタイル): "japanese, koto, ambient, peaceful"
    ├── lyrics: 歌詞またはインスト指定
    ├── duration: 30 (秒)
    └── steps: 60
    ↓
[ACE-Step Audio Decode]
    ↓
[Save Audio]
```

**タグの例**:
```
インスト:
  "orchestral, epic, strings, no vocals"
  "lo-fi, hip hop, piano, chill"
  "japanese traditional, koto, shamisen, ambient"

ボーカル付き:
  "j-pop, female vocal, upbeat, synthesizer"
  "anime ost, emotional, piano vocal"
```

**OSS 利用の利点**:
```
1. 著作権の懸念が最小 (自前サーバーで生成)
2. 月額制限なし (GPU があれば無制限)
3. 商業クライアント案件で安心
4. プロンプト次第で Suno に近い品質
```

---

## 6b-3. ElevenLabs SFX (30min) — `elevenlabs_sfx.py`

```python
# elevenlabs_sfx.py
import os
from dotenv import load_dotenv
from elevenlabs import ElevenLabs

load_dotenv()

client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))


def generate_sfx(
    prompt: str,
    duration_seconds: float = 3.0,
    output_path: str = "output/sfx.mp3",
) -> str:
    """テキストから効果音を生成"""
    result = client.text_to_sound_effects.convert(
        text=prompt,
        duration_seconds=duration_seconds,
        prompt_influence=0.3,  # 0: 完全自由 〜 1: プロンプトに忠実
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        for chunk in result:
            f.write(chunk)
    print(f"SFX 保存: {output_path}")
    return output_path


def generate_scene_sfx(scenes: list[dict]) -> list[str]:
    """シーン一覧から SFX を一括生成"""
    outputs = []
    for i, scene in enumerate(scenes):
        output_path = f"output/sfx_{i:02d}_{scene['name']}.mp3"
        generate_sfx(
            prompt=scene["prompt"],
            duration_seconds=scene.get("duration", 3.0),
            output_path=output_path,
        )
        outputs.append(output_path)
    return outputs


if __name__ == "__main__":
    # 30秒動画の典型的なシーン別 SFX
    scenes = [
        {
            "name": "intro",
            "prompt": "gentle wind chime, japanese garden ambience, birds chirping",
            "duration": 3.0,
        },
        {
            "name": "transition",
            "prompt": "whoosh, fast swoosh, cinematic transition sound",
            "duration": 1.5,
        },
        {
            "name": "typing",
            "prompt": "keyboard typing, mechanical keyboard, office ambience",
            "duration": 3.0,
        },
        {
            "name": "notification",
            "prompt": "soft notification chime, pleasant, clean",
            "duration": 1.0,
        },
        {
            "name": "outro",
            "prompt": "ocean waves, peaceful, fade out",
            "duration": 5.0,
        },
    ]

    sfx_files = generate_scene_sfx(scenes)
    print(f"\n生成完了: {len(sfx_files)} 個の SFX")
    for f in sfx_files:
        print(f"  {f}")
```

---

## 6b-4. 動画への音響レイヤリング (30min) — `mix_audio.py`

### LUFS と音量正規化

LUFS (Loudness Units Full Scale) は主観的な「うるささ」を測る指標です。

| プラットフォーム | 推奨 LUFS | 備考 |
|-------------|---------|------|
| TikTok | -14 LUFS | 超えるとクリッピングの恐れ |
| YouTube | -14 LUFS | YT 側でも正規化される |
| Instagram Reels | -14〜-16 LUFS | |
| Spotify (音楽) | -14 LUFS | |

### 音量バランスの目安

```
BGM (バックグラウンド):   -20 dBFS 〜 -18 dBFS
ナレーション (メイン):    -12 dBFS 〜 -10 dBFS (フォアグラウンド)
SFX (効果音):            -18 dBFS 〜 -15 dBFS (シーンに応じて)

全体目標:                -14 LUFS (TikTok/YouTube 向け)
```

### コード — `mix_audio.py`

```python
# mix_audio.py
import subprocess
import os


def normalize_lufs(input_path: str, output_path: str, target_lufs: float = -14.0) -> str:
    """音声を目標 LUFS に正規化 (2パス)"""
    # パス1: LUFS を測定
    probe_cmd = [
        "ffmpeg", "-i", input_path,
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    # (実際は JSON をパースして 2パス正規化するが、簡易版として下記)

    # 簡易: loudnorm フィルターで単パス正規化
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"正規化: {output_path} ({target_lufs} LUFS)")
    return output_path


def mix_bgm_narration_sfx(
    video_path: str,
    narration_path: str,
    bgm_path: str,
    sfx_paths: list[str],
    sfx_start_times: list[float],
    output_path: str = "output/final_mix.mp4",
    bgm_volume: float = 0.15,      # BGM は小さめ
    narration_volume: float = 1.0,  # ナレーションはそのまま
) -> str:
    """
    動画 + ナレーション + BGM + 複数 SFX を合成
    sfx_start_times: 各 SFX の開始時刻 (秒)
    """
    inputs = ["-i", video_path, "-i", narration_path, "-i", bgm_path]
    for sfx in sfx_paths:
        inputs += ["-i", sfx]

    # フィルターグラフ構築
    filter_parts = []

    # ナレーション: ボリューム調整
    filter_parts.append(f"[1:a]volume={narration_volume}[narr]")

    # BGM: ボリューム調整 + ループ (動画の長さに合わせる)
    filter_parts.append(f"[2:a]volume={bgm_volume},aloop=loop=-1:size=44100[bgm_loop]")

    # SFX: タイムスタンプで配置
    sfx_labels = []
    for i, (sfx, t) in enumerate(zip(sfx_paths, sfx_start_times)):
        label = f"sfx{i}"
        filter_parts.append(f"[{i+3}:a]adelay={int(t*1000)}|{int(t*1000)}[{label}]")
        sfx_labels.append(f"[{label}]")

    # 全チャンネルをミックス
    all_inputs = "[narr][bgm_loop]" + "".join(sfx_labels)
    n_inputs = 2 + len(sfx_paths)
    filter_parts.append(f"{all_inputs}amix=inputs={n_inputs}:duration=first[audio_out]")

    filter_graph = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_graph,
        "-map", "0:v",
        "-map", "[audio_out]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"最終ミックス完了: {output_path}")
    return output_path


def simple_mix(
    video_path: str,
    bgm_path: str,
    narration_path: str,
    output_path: str = "output/simple_mix.mp4",
) -> str:
    """シンプルな 3 トラックミックス"""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", bgm_path,
        "-i", narration_path,
        "-filter_complex",
        "[1:a]volume=0.15[bgm];[2:a]volume=1.0[narr];[bgm][narr]amix=inputs=2[a]",
        "-map", "0:v",
        "-map", "[a]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"ミックス完了: {output_path}")
    return output_path


if __name__ == "__main__":
    # 使用例
    simple_mix(
        video_path="../../module-4-video-practice/4b-python-api/output/kling_yukata.mp4",
        bgm_path="output/lofi_bgm.mp3",
        narration_path="../6a-tts/output/elevenlabs_out.mp3",
        output_path="output/final_30sec.mp4",
    )
```

---

## 成果物チェックリスト

- [ ] Suno で BGM (インスト) を 1 曲生成して `output/lofi_bgm.mp3` に保存した
- [ ] ElevenLabs SFX でシーン別効果音を 3 個以上生成した
- [ ] `mix_audio.py` で BGM + ナレーション を合成した動画ファイルを出力した
- [ ] 出力動画を再生して音量バランスが適切か確認した
- [ ] (任意) ACE-Step を ComfyUI で動かして OSS 音楽生成を体験した
