# Module 7 — 統合制作 (3h)

## 学習目標

- 学んだツールを 1 本のパイプラインに統合し、30 秒の完成作品を作る
- Python 1 スクリプトで複数 API をオーケストレーションできる
- DaVinci Resolve / CapCut で最低限の編集・書き出しができる

---

## 作品テーマ (3 択から選ぶ)

| テーマ | 説明 | 推奨スタイル |
|--------|------|------------|
| A. 短編映像 | 30 秒のミニストーリー (旅・日常・SFなど) | ナレーション + 映像美 |
| B. MV (Music Video) | Suno で生成した楽曲に映像を付ける | ビートに合わせたカット |
| C. 商品紹介動画 | 実在または架空の商品のプロモ動画 | プロフェッショナル・説得力 |

---

## 7-1. パイプライン設計 (30min)

### 典型的なパイプライン例

```
① 脚本・シーン分割 (GPT-4o)
        ↓
② 各シーンの静止画生成 (Flux in ComfyUI)
        ↓
③ 静止画 → 動画 (WAN 2.2 I2V or Kling I2V)
        ↓
④ BGM 生成 (Suno or ACE-Step)
        ↓
⑤ ナレーション生成 (ElevenLabs or VOICEVOX)
        ↓
⑥ SFX 生成 (ElevenLabs SFX)
        ↓
⑦ 映像 + 音声合成 (ffmpeg)
        ↓
⑧ 最終編集・書き出し (DaVinci / CapCut)
```

### どこを OSS、どこを API にするか

| ステップ | OSS 選択肢 | API 選択肢 | 推奨 |
|---------|-----------|-----------|------|
| 脚本 | — | GPT-4o | API |
| 静止画 | Flux (ComfyUI) | DALL-E 3 | OSS (品質・コスト) |
| 動画 | WAN 2.2 | Kling / Minimax | 品質重視→API、コスト→OSS |
| BGM | ACE-Step | Suno | 著作権重視→OSS |
| ナレーション | VOICEVOX | ElevenLabs | 日本語→VOICEVOX、クローン→EL |
| SFX | — | ElevenLabs SFX | API |

### 並列化できる部分・順序制約がある部分

```
並列実行可能:
  BGM 生成 ‖ SFX 生成 ‖ ナレーション生成
  (映像と独立して実行できる)

順序制約あり:
  脚本 → 静止画 → 動画 (前工程の出力が入力になる)
  動画 + 音声 → 最終合成

→ Python で並列化すると全体時間を短縮できる
```

---

## 7-2. Python オーケストレーション (60min) — `pipeline.py`

### フォルダ構成

```
module-7-capstone/
├── pipeline.py         ← 本スクリプト
├── config.py           ← シーン定義・設定
├── utils/
│   └── cost_tracker.py ← コスト集計
├── assets/
│   └── scenes/         ← 静止画の入力 (手動で準備)
└── output/
    ├── images/
    ├── videos/
    ├── audio/
    └── final.mp4
```

### `config.py` — シーン定義

```python
# config.py

THEME = "A"  # A: 短編映像 / B: MV / C: 商品紹介

SCENES = [
    {
        "id": "scene_01",
        "duration": 5,
        "image_prompt": (
            "A traditional Japanese shrine gate (torii) at dawn, "
            "mist rising, golden light, Flux realistic, 8K"
        ),
        "video_prompt": "gentle mist swirling, slow camera tilt up, peaceful",
        "narration": "古都の夜明け。朱塗りの鳥居に、最初の光が差し込む。",
        "sfx_prompt": "morning birds chirping, distant temple bell, mist ambience",
        "sfx_duration": 5.0,
    },
    {
        "id": "scene_02",
        "duration": 7,
        "image_prompt": (
            "Close-up of a Japanese woman in kimono preparing matcha tea, "
            "wooden table, steam, cinematic lighting, Flux"
        ),
        "video_prompt": "steam rising from tea bowl, hands gently stirring, close-up macro",
        "narration": "丁寧に点てられた一杯の抹茶。その緑は、何百年もの知恵の色。",
        "sfx_prompt": "tea ceremony sounds, bamboo ladle, quiet room",
        "sfx_duration": 7.0,
    },
    {
        "id": "scene_03",
        "duration": 8,
        "image_prompt": (
            "Aerial view of Tokyo at night, neon lights reflection in rain puddles, "
            "cyberpunk mood, cinematic, 8K"
        ),
        "video_prompt": "camera slowly pulling back, city lights twinkling, rain drops",
        "narration": "伝統と革新が交差する街、東京。その夜景は、今も進化し続けている。",
        "sfx_prompt": "city rain ambience, distant traffic, neon hum",
        "sfx_duration": 8.0,
    },
    {
        "id": "scene_04",
        "duration": 10,
        "image_prompt": (
            "Young Japanese creator working on AI art at computer desk, "
            "multiple screens, warm creative studio, cinematic"
        ),
        "video_prompt": "screens flickering with AI-generated art, hands typing, focus",
        "narration": "生成AIは、クリエイターの可能性を無限に広げる。あなたの想像力が、そのまま映像になる時代が来た。",
        "sfx_prompt": "keyboard typing, creative studio ambience, soft electronic hum",
        "sfx_duration": 10.0,
    },
]

BGM_PROMPT = "ambient japanese instrumental, koto and piano, cinematic, no vocals, 70 BPM"
BGM_DURATION = 32
```

### `pipeline.py` — メインスクリプト

```python
# pipeline.py
import os
import time
import concurrent.futures
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from config import SCENES, BGM_PROMPT, BGM_DURATION
# 各モジュールから関数を import (実際には path を調整)

ASSETS_DIR = Path("assets/scenes")
OUTPUT_DIR = Path("output")


def step1_generate_narrations() -> dict[str, str]:
    """全シーンのナレーションを並列生成"""
    from elevenlabs import ElevenLabs, VoiceSettings
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

    results = {}
    for scene in SCENES:
        sid = scene["id"]
        out = OUTPUT_DIR / "audio" / f"{sid}_narration.mp3"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            print(f"スキップ (既存): {out}")
            results[sid] = str(out)
            continue

        audio = client.text_to_speech.convert(
            text=scene["narration"],
            voice_id="pNInz6obpgDQGcFmaJgB",
            model_id="eleven_multilingual_v2",
            voice_settings=VoiceSettings(stability=0.5, similarity_boost=0.75),
        )
        with open(out, "wb") as f:
            for chunk in audio:
                f.write(chunk)
        print(f"ナレーション生成: {out}")
        results[sid] = str(out)
    return results


def step2_generate_sfx() -> dict[str, str]:
    """全シーンの SFX を並列生成"""
    from elevenlabs import ElevenLabs
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

    results = {}
    for scene in SCENES:
        sid = scene["id"]
        out = OUTPUT_DIR / "audio" / f"{sid}_sfx.mp3"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            results[sid] = str(out)
            continue

        sfx = client.text_to_sound_effects.convert(
            text=scene["sfx_prompt"],
            duration_seconds=scene["sfx_duration"],
        )
        with open(out, "wb") as f:
            for chunk in sfx:
                f.write(chunk)
        print(f"SFX 生成: {out}")
        results[sid] = str(out)
    return results


def step3_generate_bgm() -> str:
    """BGM を生成 (Suno)"""
    out = OUTPUT_DIR / "audio" / "bgm.mp3"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"スキップ (既存): {out}")
        return str(out)

    import requests
    API_KEY = os.getenv("SUNO_API_KEY")
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    resp = requests.post(
        f"{os.getenv('SUNO_BASE_URL')}/generate",
        headers=headers,
        json={"prompt": BGM_PROMPT, "make_instrumental": True, "wait_audio": False},
    )
    resp.raise_for_status()
    clips = resp.json()
    clip_id = clips[0]["id"]

    # ポーリング
    deadline = time.time() + 300
    while time.time() < deadline:
        status_resp = requests.get(
            f"{os.getenv('SUNO_BASE_URL')}/get",
            headers=headers,
            params={"ids": clip_id},
        )
        data = status_resp.json()[0]
        if data["status"] == "complete":
            import urllib.request
            urllib.request.urlretrieve(data["audio_url"], out)
            print(f"BGM 生成: {out}")
            return str(out)
        time.sleep(10)
    raise TimeoutError("BGM 生成タイムアウト")


def step4_generate_videos(image_dir: Path) -> dict[str, str]:
    """静止画 → 動画 (Kling I2V)。画像は events/scenes/ に手動で用意"""
    import base64, requests, jwt
    ACCESS_KEY = os.getenv("KLING_ACCESS_KEY")
    SECRET_KEY = os.getenv("KLING_SECRET_KEY")

    def get_token():
        now = int(time.time())
        return jwt.encode({"iss": ACCESS_KEY, "exp": now + 1800, "nbf": now - 5},
                          SECRET_KEY, algorithm="HS256")

    results = {}
    for scene in SCENES:
        sid = scene["id"]
        out = OUTPUT_DIR / "videos" / f"{sid}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            results[sid] = str(out)
            continue

        img_path = image_dir / f"{sid}.png"
        if not img_path.exists():
            print(f"画像なし、スキップ: {img_path}")
            continue

        with open(img_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        token = get_token()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        resp = requests.post(
            "https://api.klingai.com/v1/videos/image2video",
            headers=headers,
            json={
                "model_name": "kling-v2",
                "image": img_b64,
                "prompt": scene["video_prompt"],
                "duration": str(min(scene["duration"], 10)),
                "mode": "standard",
            },
        )
        resp.raise_for_status()
        task_id = resp.json()["data"]["task_id"]

        # ポーリング
        deadline = time.time() + 600
        while time.time() < deadline:
            r = requests.get(
                f"https://api.klingai.com/v1/videos/image2video/{task_id}",
                headers={"Authorization": f"Bearer {get_token()}"},
            )
            data = r.json()["data"]
            if data["task_status"] == "succeed":
                url = data["task_result"]["videos"][0]["url"]
                r2 = requests.get(url, stream=True)
                with open(out, "wb") as f:
                    for chunk in r2.iter_content(8192):
                        f.write(chunk)
                print(f"動画生成: {out}")
                results[sid] = str(out)
                break
            time.sleep(10)

    return results


def step5_assemble(
    video_paths: dict[str, str],
    narration_paths: dict[str, str],
    sfx_paths: dict[str, str],
    bgm_path: str,
) -> str:
    """ffmpeg で全素材をアセンブル"""
    import subprocess

    # シーンごとに動画+ナレーション+SFX を合成
    scene_videos = []
    for scene in SCENES:
        sid = scene["id"]
        if sid not in video_paths:
            continue
        out = str(OUTPUT_DIR / "videos" / f"{sid}_with_audio.mp4")
        narr = narration_paths.get(sid, "")
        sfx = sfx_paths.get(sid, "")

        if narr and sfx:
            cmd = [
                "ffmpeg", "-y",
                "-i", video_paths[sid],
                "-i", narr,
                "-i", sfx,
                "-filter_complex",
                "[1:a]volume=1.0[n];[2:a]volume=0.4[s];[n][s]amix=inputs=2[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-shortest", out,
            ]
        elif narr:
            cmd = [
                "ffmpeg", "-y",
                "-i", video_paths[sid], "-i", narr,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-shortest", out,
            ]
        else:
            out = video_paths[sid]

        subprocess.run(cmd, check=True)
        scene_videos.append(out)

    if not scene_videos:
        raise RuntimeError("合成する動画がありません")

    # 全シーンを連結
    concat_list = OUTPUT_DIR / "concat_list.txt"
    with open(concat_list, "w") as f:
        for v in scene_videos:
            f.write(f"file '{Path(v).absolute()}'\n")

    concat_out = str(OUTPUT_DIR / "concat.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list), "-c", "copy", concat_out,
    ], check=True)

    # BGM をオーバーレイ
    final_out = str(OUTPUT_DIR / "final.mp4")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", concat_out,
        "-i", bgm_path,
        "-filter_complex", "[1:a]volume=0.12,aloop=loop=-1:size=44100[bgm];[0:a][bgm]amix=inputs=2:duration=first[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac",
        "-shortest", final_out,
    ], check=True)

    print(f"\n完成: {final_out}")
    return final_out


def main():
    print("=== パイプライン開始 ===\n")

    # 音声系は並列実行
    print("Step 1-3: 音声生成 (並列)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        f_narr = executor.submit(step1_generate_narrations)
        f_sfx = executor.submit(step2_generate_sfx)
        f_bgm = executor.submit(step3_generate_bgm)
        narration_paths = f_narr.result()
        sfx_paths = f_sfx.result()
        bgm_path = f_bgm.result()

    # 動画生成 (静止画は assets/scenes/ に手動で配置)
    print("\nStep 4: 動画生成...")
    video_paths = step4_generate_videos(ASSETS_DIR)

    # 最終アセンブル
    print("\nStep 5: アセンブル...")
    final = step5_assemble(video_paths, narration_paths, sfx_paths, bgm_path)

    print(f"\n=== 完成 ===\n{final}")


if __name__ == "__main__":
    main()
```

---

## 7-3. 仕上げ編集 (60min)

### CapCut での最小限の編集

```
1. output/final.mp4 を CapCut にインポート
2. 不要な部分をカット (ドラッグで選択 → 削除)
3. トランジションを追加 (クリップ間の「+」ボタン)
4. テキスト → 字幕を追加 (フォント: Noto Sans JP 推奨)
5. 書き出し:
   - TikTok: 1080×1920 / 30fps / 高品質
   - YouTube Shorts: 同上
   - Instagram Reels: 1080×1920 / 30fps
```

### DaVinci Resolve での最小限の編集

```
1. File → Import Media → output/ フォルダ
2. タイムラインにドラッグ
3. カット:
   - I/O マーカーで選択範囲を決めて Delete
4. トランジション:
   - Effects → Video Transitions → Cross Dissolve を配置
5. 字幕:
   - Fairlight → Caption → SRT をインポート or 手動入力
6. 書き出し:
   - Deliver → YouTube / Custom Export
   - H.264 / H.265, MP4, 適切なビットレート設定
```

### 書き出し設定の目安

| 用途 | コーデック | 解像度 | フレームレート | ビットレート |
|------|-----------|--------|-------------|------------|
| TikTok | H.264 | 1080×1920 | 30fps | 8〜12 Mbps |
| YouTube Shorts | H.264/H.265 | 1080×1920 | 30fps | 8〜15 Mbps |
| Instagram Reels | H.264 | 1080×1920 | 30fps | 8 Mbps |
| YouTube (横) | H.264/H.265 | 1920×1080 | 30fps | 8〜15 Mbps |

---

## 7-4. 提出と講評 (30min)

### 提出方法

```
提出物:
1. 完成動画ファイル (MP4, 30秒前後)
2. 使用ツール・API リスト
3. 制作の工夫・苦労した点 (200字程度)

提出先: [講師から案内される Google Drive フォルダ]
期限: [講師指定]
```

### 講師・スタッフからのフィードバック観点

| 観点 | チェックポイント |
|------|--------------|
| 映像品質 | フレーム間の一貫性、解像度、明るさ |
| 音声品質 | ナレーションの自然さ、BGM バランス |
| 編集 | カットのタイミング、トランジションの適切さ |
| 統合感 | 映像・音楽・ナレーションのテーマ一致 |
| 技術的挑戦 | 新しい手法・ツールへの挑戦 |

### 自己評価シート

```
□ 映像: ComfyUI か API で生成したクリップが含まれている
□ 音声: TTS ナレーションが含まれている
□ 音楽: BGM が適切なボリュームで流れている
□ 長さ: 25〜40秒の範囲に収まっている
□ 書き出し: SNS 向けフォーマットで書き出している
□ 感想: 制作過程で最も難しかった点をメモした
```

---

## コスト集計 — `utils/cost_tracker.py`

```python
# utils/cost_tracker.py

COSTS = {
    "kling_standard_5s": 0.06,     # 5秒 Standard モード概算
    "minimax_per_sec": 0.009,
    "veo3_per_sec": 0.50,          # 要確認
    "elevenlabs_per_1k_chars": 0.30,
    "suno_per_song": 0.016,        # Pro プラン 500曲/$8
    "elevenlabs_sfx_per_gen": 0.01,
}


class CostTracker:
    def __init__(self):
        self._log = []

    def add(self, item: str, qty: float, unit: str, cost_each: float):
        total = qty * cost_each
        self._log.append({"item": item, "qty": qty, "unit": unit, "cost": total})
        print(f"  コスト追加: {item} × {qty} {unit} = ${total:.3f}")

    def total(self) -> float:
        return sum(e["cost"] for e in self._log)

    def report(self):
        print("\n=== コスト内訳 ===")
        for e in self._log:
            print(f"  {e['item']}: {e['qty']} {e['unit']} = ${e['cost']:.3f}")
        print(f"  合計: ${self.total():.3f}")


tracker = CostTracker()
```

---

## 成果物チェックリスト

- [ ] `config.py` にシーン定義を書いた
- [ ] `pipeline.py` の全ステップが実行できた
- [ ] `output/final.mp4` が生成された
- [ ] CapCut または DaVinci で最終編集した
- [ ] SNS 向けフォーマットで書き出した
- [ ] 提出フォームに動画をアップロードした
