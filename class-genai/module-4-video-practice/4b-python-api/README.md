# 4b. API 動画生成 in Python (4h)

## 学習目標

- 3 社の動画生成 API を Python から呼び出せる
- Submit → Poll → Download の非同期パターンを自在に書ける
- コスト・レート制限を意識したエラーハンドリングができる

---

## フォルダ構成

```
4b-python-api/
├── .env                    ← API キー (Git に上げない)
├── output/                 ← 生成動画の保存先
├── utils/
│   └── job_poller.py       ← 共通ポーリングユーティリティ
├── veo3_example.py
├── kling_example.py
├── minimax_example.py
└── post_process.py
```

---

## 共通ユーティリティ — `utils/job_poller.py`

全 API で使い回せる汎用ポーリング関数:

```python
# utils/job_poller.py
import time
import requests
from typing import Callable, Any

def poll_until_done(
    check_fn: Callable[[], dict],
    is_done: Callable[[dict], bool],
    is_failed: Callable[[dict], bool],
    get_error: Callable[[dict], str],
    interval: float = 5.0,
    timeout: float = 300.0,
    verbose: bool = True,
) -> dict:
    """
    check_fn: () → dict  (APIにポーリングして状態を取得)
    is_done:  dict → bool
    is_failed: dict → bool
    get_error: dict → str
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = check_fn()
        if is_done(result):
            return result
        if is_failed(result):
            raise RuntimeError(f"生成失敗: {get_error(result)}")
        if verbose:
            elapsed = timeout - (deadline - time.time())
            print(f"  待機中... {elapsed:.0f}s / {timeout}s")
        time.sleep(interval)
    raise TimeoutError(f"{timeout}秒経過してもジョブが完了しませんでした")


def download_file(url: str, dest: str, verbose: bool = True) -> None:
    import os
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("Content-Length", 0))
    written = 0
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            written += len(chunk)
            if verbose and total:
                pct = written / total * 100
                print(f"\r  ダウンロード中: {pct:.1f}%", end="", flush=True)
    if verbose:
        print(f"\n  保存: {dest}")
```

---

## 4b-1. Veo 3 (Google) (60min) — `veo3_example.py`

### API キー取得

1. [Google AI Studio](https://aistudio.google.com) にアクセス
2. 右上の「Get API Key」→ 新しいキーを作成
3. `.env` に `GOOGLE_API_KEY=AIza...` を追加

> **Vertex AI vs AI Studio**: 商用本番用途は Vertex AI (GCP) を使う。学習目的は AI Studio で OK。

### インストール

```bash
pip install google-genai
```

### コード — `veo3_example.py`

```python
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

def generate_video_veo3(
    prompt: str,
    output_path: str = "output/veo3_output.mp4",
    duration_seconds: int = 8,
) -> str:
    print(f"Veo 3 生成開始: {prompt[:50]}...")

    operation = client.models.generate_videos(
        model="veo-003",
        prompt=prompt,
        config=types.GenerateVideoConfig(
            duration_seconds=duration_seconds,
            # aspect_ratio: "16:9" or "9:16"
        ),
    )

    # ポーリング (Veo は operation ベース)
    while not operation.done:
        print("  生成中...")
        time.sleep(10)
        operation = client.operations.get(operation)

    if operation.error:
        raise RuntimeError(f"Veo 3 エラー: {operation.error}")

    # 動画を保存
    video = operation.response.generated_videos[0]
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    client.files.download(file=video.video, download_path=output_path)
    print(f"保存完了: {output_path}")
    return output_path


if __name__ == "__main__":
    result = generate_video_veo3(
        prompt=(
            "A serene Japanese garden at sunrise, koi fish swimming in a pond, "
            "cherry blossoms falling, gentle wind, ambient nature sounds, "
            "cinematic 4K, shallow depth of field"
        ),
        output_path="output/japanese_garden.mp4",
    )
    print(f"完成: {result}")
```

### 料金の確認方法

```python
# 生成前に概算コストを計算
seconds = 8
cost_per_second = 0.35  # Veo 2 の場合 (Veo 3 は要確認)
print(f"概算コスト: ${seconds * cost_per_second:.2f}")
```

---

## 4b-2. Kling 2 (60min) — `kling_example.py`

### API キー取得

1. [Kling AI Platform](https://platform.klingai.com) でアカウント作成
2. API Keys ページで Access Key と Secret Key を取得
3. `.env` に追加:
   ```
   KLING_ACCESS_KEY=your_access_key
   KLING_SECRET_KEY=your_secret_key
   ```

### JWT 認証の実装

Kling は Bearer Token ではなく JWT (JSON Web Token) を自前生成します。

```bash
pip install PyJWT requests
```

```python
import jwt
import time

def get_kling_token(access_key: str, secret_key: str) -> str:
    """Kling 用 JWT トークンを生成 (有効期限: 30分)"""
    now = int(time.time())
    payload = {
        "iss": access_key,
        "exp": now + 1800,   # 30分後に失効
        "nbf": now - 5,      # 5秒前から有効 (時計のズレ対策)
    }
    return jwt.encode(payload, secret_key, algorithm="HS256")
```

### コード — `kling_example.py`

```python
import os
import requests
import jwt
import time
from dotenv import load_dotenv
from utils.job_poller import poll_until_done, download_file

load_dotenv()

ACCESS_KEY = os.getenv("KLING_ACCESS_KEY")
SECRET_KEY = os.getenv("KLING_SECRET_KEY")
BASE_URL = "https://api.klingai.com"


def get_token() -> str:
    now = int(time.time())
    payload = {"iss": ACCESS_KEY, "exp": now + 1800, "nbf": now - 5}
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def generate_t2v(
    prompt: str,
    duration: int = 5,          # 5 or 10
    mode: str = "standard",     # "standard" or "professional"
    output_path: str = "output/kling_t2v.mp4",
) -> str:
    token = get_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # 1. ジョブ投入
    resp = requests.post(
        f"{BASE_URL}/v1/videos/text2video",
        headers=headers,
        json={
            "model_name": "kling-v2",
            "prompt": prompt,
            "duration": str(duration),
            "mode": mode,
            "aspect_ratio": "16:9",
        },
    )
    resp.raise_for_status()
    task_id = resp.json()["data"]["task_id"]
    print(f"ジョブ投入: task_id={task_id}")

    # 2. ポーリング
    def check():
        r = requests.get(
            f"{BASE_URL}/v1/videos/text2video/{task_id}",
            headers={"Authorization": f"Bearer {get_token()}"},
        )
        r.raise_for_status()
        return r.json()["data"]

    result = poll_until_done(
        check_fn=check,
        is_done=lambda d: d["task_status"] == "succeed",
        is_failed=lambda d: d["task_status"] == "failed",
        get_error=lambda d: d.get("task_status_msg", "Unknown error"),
        interval=10,
        timeout=600,
    )

    # 3. ダウンロード
    video_url = result["task_result"]["videos"][0]["url"]
    download_file(video_url, output_path)
    return output_path


def generate_i2v(
    image_path: str,
    prompt: str,
    duration: int = 5,
    output_path: str = "output/kling_i2v.mp4",
) -> str:
    """画像ファイルを Base64 エンコードして I2V を実行"""
    import base64
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    token = get_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    resp = requests.post(
        f"{BASE_URL}/v1/videos/image2video",
        headers=headers,
        json={
            "model_name": "kling-v2",
            "image": image_b64,
            "prompt": prompt,
            "duration": str(duration),
            "mode": "standard",
        },
    )
    resp.raise_for_status()
    task_id = resp.json()["data"]["task_id"]
    print(f"I2V ジョブ投入: task_id={task_id}")

    def check():
        r = requests.get(
            f"{BASE_URL}/v1/videos/image2video/{task_id}",
            headers={"Authorization": f"Bearer {get_token()}"},
        )
        r.raise_for_status()
        return r.json()["data"]

    result = poll_until_done(
        check_fn=check,
        is_done=lambda d: d["task_status"] == "succeed",
        is_failed=lambda d: d["task_status"] == "failed",
        get_error=lambda d: d.get("task_status_msg", "Unknown"),
        interval=10,
        timeout=600,
    )

    video_url = result["task_result"]["videos"][0]["url"]
    download_file(video_url, output_path)
    return output_path


if __name__ == "__main__":
    result = generate_t2v(
        prompt=(
            "A young Japanese woman in a summer yukata, walking along a seaside promenade "
            "at dusk, holding a paper lantern, warm golden light, cinematic slow motion, 4K"
        ),
        duration=5,
        mode="professional",
        output_path="output/kling_yukata.mp4",
    )
    print(f"完成: {result}")
```

---

## 4b-3. Minimax / Hailuo 02 (60min) — `minimax_example.py`

### API キー取得

1. [Minimax Platform](https://platform.minimax.chat) でアカウント作成
2. API Keys → 新しいキーを発行
3. Group ID も控えておく
4. `.env` に追加:
   ```
   MINIMAX_API_KEY=your_api_key
   MINIMAX_GROUP_ID=your_group_id
   ```

### コード — `minimax_example.py`

```python
import os
import requests
from dotenv import load_dotenv
from utils.job_poller import poll_until_done, download_file

load_dotenv()

API_KEY = os.getenv("MINIMAX_API_KEY")
GROUP_ID = os.getenv("MINIMAX_GROUP_ID")
BASE_URL = "https://api.minimax.chat/v1"


def generate_video(
    prompt: str,
    model: str = "video-01",  # Hailuo 02 は "video-01" か最新モデル名を確認
    output_path: str = "output/minimax_output.mp4",
) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    # 1. ジョブ投入
    resp = requests.post(
        f"{BASE_URL}/video_generation",
        headers=headers,
        json={
            "model": model,
            "prompt": prompt,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    task_id = data["task_id"]
    print(f"Minimax ジョブ投入: task_id={task_id}")

    # 2. ポーリング
    def check():
        r = requests.get(
            f"{BASE_URL}/query/video_generation?task_id={task_id}",
            headers=headers,
        )
        r.raise_for_status()
        return r.json()

    result = poll_until_done(
        check_fn=check,
        is_done=lambda d: d["status"] == "Success",
        is_failed=lambda d: d["status"] == "Fail",
        get_error=lambda d: str(d),
        interval=5,
        timeout=300,
    )

    # 3. file_id からダウンロード URL 取得
    file_id = result["file_id"]
    file_resp = requests.get(
        f"{BASE_URL}/files/retrieve?GroupId={GROUP_ID}&file_id={file_id}",
        headers=headers,
    )
    file_resp.raise_for_status()
    download_url = file_resp.json()["file"]["download_url"]

    download_file(download_url, output_path)
    return output_path


if __name__ == "__main__":
    result = generate_video(
        prompt=(
            "A ramen chef in Tokyo preparing a bowl of tonkotsu ramen, "
            "steam rising from the broth, close-up shots, warm restaurant lighting, "
            "cinematic food photography style, 4K"
        ),
        output_path="output/minimax_ramen.mp4",
    )
    print(f"完成: {result}")
```

---

## 4b-4. 後処理パイプライン (60min) — `post_process.py`

### 必要パッケージ

```bash
pip install ffmpeg-python Pillow
# ffmpeg 本体 (コマンドラインツール)
brew install ffmpeg      # Mac
winget install ffmpeg    # Windows
sudo apt install ffmpeg  # Linux
```

### コード — `post_process.py`

```python
import subprocess
import os

def trim_video(input_path: str, start: float, end: float, output_path: str) -> str:
    """動画をトリミング"""
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ss", str(start),
        "-to", str(end),
        "-c", "copy",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"トリミング完了: {output_path}")
    return output_path


def convert_for_social(
    input_path: str,
    output_path: str,
    platform: str = "tiktok",  # tiktok, reels, shorts, youtube
) -> str:
    """SNS 向けフォーマットに変換"""
    profiles = {
        "tiktok":   {"width": 1080, "height": 1920, "crf": 23},
        "reels":    {"width": 1080, "height": 1920, "crf": 23},
        "shorts":   {"width": 1080, "height": 1920, "crf": 23},
        "youtube":  {"width": 1920, "height": 1080, "crf": 20},
    }
    p = profiles.get(platform, profiles["tiktok"])
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", f"scale={p['width']}:{p['height']}:force_original_aspect_ratio=decrease,"
               f"pad={p['width']}:{p['height']}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264",
        "-crf", str(p["crf"]),
        "-preset", "slow",
        "-c:a", "aac",
        "-b:a", "192k",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"{platform} 向け変換完了: {output_path}")
    return output_path


def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    video_volume: float = 1.0,
    audio_volume: float = 1.0,
) -> str:
    """動画と音声をマージ (既存音声は除去)"""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-map", "0:v",
        "-map", "1:a",
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"音声合成完了: {output_path}")
    return output_path


def upscale_with_realesrgan(input_path: str, output_path: str, scale: int = 2) -> str:
    """Real-ESRGAN でアップスケール (要: realesrgan-ncnn-vulkan のインストール)"""
    cmd = [
        "realesrgan-ncnn-vulkan",
        "-i", input_path,
        "-o", output_path,
        "-n", "realesrgan-x4plus",
        "-s", str(scale),
        "-f", "mp4",
    ]
    subprocess.run(cmd, check=True)
    print(f"アップスケール完了: {output_path}")
    return output_path


if __name__ == "__main__":
    # 使用例: Kling で生成した動画を TikTok 向けに変換
    trimmed = trim_video("output/kling_yukata.mp4", start=0, end=5, output_path="output/trimmed.mp4")
    convert_for_social(trimmed, "output/tiktok_ready.mp4", platform="tiktok")
```

---

## コスト比較表 (2025年5月時点 / 要確認)

| API | 5秒クリップ | 10秒クリップ | 備考 |
|-----|-----------|------------|------|
| Veo 3 | ~$1.75 | ~$3.50 | 秒 $0.35 換算 (Veo 2 ベース) |
| Kling Standard | 5 クレジット | 10 クレジット | $10 = 166クレジット換算 |
| Minimax | ~$0.045 | ~$0.09 | 秒 $0.009 |

> 最新レートは各社ダッシュボードで必ず確認してください。

---

## 成果物チェックリスト

- [ ] `utils/job_poller.py` が動作する
- [ ] Veo 3 / Kling / Minimax のいずれか 1 つで動画生成が成功した
- [ ] `post_process.py` で SNS 向けフォーマットに変換できた
- [ ] 非同期ジョブのパターンが自分のコードとして書けた
