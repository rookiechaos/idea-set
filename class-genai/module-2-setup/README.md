# Module 2 — 環境構築 (2h)

## 学習目標

- ComfyUI を起動して Flux で静止画 1 枚生成できる
- Python 仮想環境を作成し、API キーを `.env` で安全に管理できる
- ElevenLabs SDK から日本語 TTS を実行し、MP3 を保存できる

---

## 事前チェックリスト

以下を受講前に確認してください。

```bash
# Python バージョン確認 (3.10 以上必須)
python3 --version

# Git 確認
git --version

# ディスク空き容量: 最低 30GB 推奨
# (ComfyUI + モデル + 生成ファイル)
```

---

## 2-1. ComfyUI 最小セットアップ (45min)

### インストール方法の選択

| 方法 | 対象 | 難易度 |
|------|------|--------|
| Windows Portable | Windows ユーザー | ★☆☆ |
| Mac (Homebrew) | Apple Silicon | ★★☆ |
| Linux (git clone) | NVIDIA GPU 環境 | ★★☆ |
| Google Colab | GPU なし / 試すだけ | ★☆☆ |
| RunPod | GPU なし / 本格使用 | ★★☆ |

### Windows Portable 版

```
1. https://github.com/comfyanonymous/ComfyUI から
   "Direct link to download" → ComfyUI_windows_portable_nvidia.7z をダウンロード
2. 展開 → ComfyUI フォルダを任意の場所に置く
3. run_nvidia_gpu.bat をダブルクリック
4. ブラウザで http://127.0.0.1:8188 が開けば成功
```

### Mac (Apple Silicon)

```bash
# Homebrew が入っていない場合
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 必要パッケージ
brew install python@3.11 git

# ComfyUI 本体
git clone https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 起動
python main.py --force-fp16
```

> **Mac の注意点**: `--force-fp16` フラグが重要です。MPS バックエンドでは fp32 がメモリ不足になりやすいため。

### Google Colab (GPU なし受講者向け)

```python
# Colab セルに貼り付けて実行
!git clone https://github.com/comfyanonymous/ComfyUI
%cd ComfyUI
!pip install -r requirements.txt -q

# ngrok でトンネル (無料アカウント必要)
!pip install pyngrok -q
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_NGROK_TOKEN")

import subprocess, threading
def run():
    subprocess.run(["python", "main.py", "--listen", "0.0.0.0"])
threading.Thread(target=run, daemon=True).start()

import time; time.sleep(5)
tunnel = ngrok.connect(8188)
print(f"ComfyUI URL: {tunnel.public_url}")
```

### ComfyUI Manager の導入 (必須)

ComfyUI Manager がないと拡張やモデルの管理が大変です。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ltdrdata/ComfyUI-Manager
# ComfyUI を再起動すると Manager メニューが現れる
```

起動後、右上の **Manager** ボタン → **Install Missing Custom Nodes** → 講師が指定するノードを入れる。

### 日本語化拡張

Manager → **Install via Git URL** →
`https://github.com/AIGODLIKE/AIGODLIKE-ComfyUI-Translation`

インストール後、Settings → Language → 日本語 を選択。

### 最低限のノード操作

ComfyUI は**ノードベース**です。各ノードがブロックで、矢印でつなぐことで処理フローを作ります。

```
[Load Checkpoint] ─→ [CLIP Text Encode (ポジティブ)]─┐
                  └→ [CLIP Text Encode (ネガティブ)]─┤
                  └→ [VAE]─────────────────────────────┤
[Empty Latent] ─────────────────────────────────────────┤
                                                         ↓
                                              [KSampler]
                                                         ↓
                                              [VAE Decode]
                                                         ↓
                                              [Save Image]
```

**ハンズオン: Flux で 1 枚生成**

1. Manager → **Install Models** → `flux1-dev-fp8.safetensors` をダウンロード (約 18GB / 省メモリ版)
2. デフォルトワークフロー (Default) を読み込む
3. プロンプトに `a photorealistic cat sitting on a japanese tatami mat, cinematic lighting` と入力
4. **Queue Prompt** → 生成を待つ (初回は遅い)

---

## 2-2. Python 開発環境 (45min)

### プロジェクト分離の重要性

異なるプロジェクト間で依存パッケージが衝突しないよう、**仮想環境 (venv)** を使います。

```bash
# プロジェクトフォルダ作成
mkdir genai-class && cd genai-class

# venv 作成
python3 -m venv venv

# 有効化 (Mac/Linux)
source venv/bin/activate
# 有効化 (Windows)
venv\Scripts\activate

# プロンプトが (venv) になれば成功
```

> **uv を使う場合**: `pip install uv` → `uv venv` → `source .venv/bin/activate` でより高速に作れます。

### 必要パッケージを一括インストール

```bash
pip install \
  python-dotenv \
  requests \
  httpx \
  elevenlabs \
  google-genai \
  openai \
  Pillow \
  tqdm
```

### API キー管理 — `.env` ファイル

**絶対に API キーをコードに直書きしないこと。** GitHub に push すると即座に悪用されます。

```bash
# .env ファイルを作成 (プロジェクトルートに)
cat > .env << 'EOF'
ELEVENLABS_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
KLING_ACCESS_KEY=...
KLING_SECRET_KEY=...
MINIMAX_API_KEY=...
SUNO_API_KEY=...
OPENAI_API_KEY=sk-...
EOF

# .gitignore に追加 (必須!)
echo ".env" >> .gitignore
echo "*.mp4" >> .gitignore
echo "*.mp3" >> .gitignore
echo "output/" >> .gitignore
```

Python でのキー読み込み:

```python
from dotenv import load_dotenv
import os

load_dotenv()  # .env を読み込む

api_key = os.getenv("ELEVENLABS_API_KEY")
if not api_key:
    raise ValueError("ELEVENLABS_API_KEY が設定されていません")
```

### 非同期ジョブの典型パターン

動画・音楽生成 API はほぼ全て「Submit → Poll → Download」の 3 ステップです。

```python
import time
import requests
import os
from dotenv import load_dotenv

load_dotenv()

def submit_job(prompt: str) -> str:
    """ジョブを投入して job_id を返す"""
    resp = requests.post(
        "https://api.example.com/generate",
        json={"prompt": prompt},
        headers={"Authorization": f"Bearer {os.getenv('API_KEY')}"},
    )
    resp.raise_for_status()
    return resp.json()["job_id"]

def poll_until_done(job_id: str, interval: int = 5, timeout: int = 300) -> dict:
    """完了するまでポーリング。タイムアウト付き"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = requests.get(f"https://api.example.com/jobs/{job_id}")
        resp.raise_for_status()
        data = resp.json()
        status = data["status"]
        print(f"  [{status}] {job_id[:8]}...")
        if status == "completed":
            return data
        if status == "failed":
            raise RuntimeError(f"ジョブ失敗: {data.get('error')}")
        time.sleep(interval)
    raise TimeoutError(f"{timeout}秒経過しても完了しませんでした")

def download_file(url: str, dest: str) -> None:
    """URL からファイルをダウンロード"""
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"保存: {dest}")

# 使用例
job_id = submit_job("a sunset over mount fuji")
result = poll_until_done(job_id)
download_file(result["video_url"], "output/sunset.mp4")
```

---

## 2-3. API SDK 概観 (15min)

### 各 SDK の特徴

| API | SDK / 方式 | インストール | 認証方式 |
|-----|-----------|------------|---------|
| Google Veo 3 | `google-genai` | `pip install google-genai` | API Key (AI Studio) |
| ElevenLabs | `elevenlabs` | `pip install elevenlabs` | API Key |
| OpenAI | `openai` | `pip install openai` | API Key |
| Kling 2 | REST 直叩き | なし | JWT (HMAC-SHA256) |
| Minimax | REST 直叩き | なし | API Key + Group ID |
| Suno | REST (非公式) | なし | API Key |

### レート制限・課金単位の見方

```
ElevenLabs:  Starter = 10,000文字/月 / Creator = 100,000文字/月
Google Veo:  $0.35/秒 (Veo 2) — Veo 3 は別途確認
Kling:       クレジット制 (480p = 5クレジット/5秒 など)
Minimax:     $0.009/秒 (Standard)
```

> 実習中は **小さいサイズ・短い秒数** から試す。いきなり高解像度・長秒数を大量に投げるとクレジットが消える。

---

## 2-4. 最初の API コール (15min)

### ハンズオン: ElevenLabs で日本語 TTS

```python
# elevenlabs_hello.py
from dotenv import load_dotenv
import os
from elevenlabs import ElevenLabs

load_dotenv()

client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

# 日本語対応の multilingual_v2 モデルを使用
audio = client.text_to_speech.convert(
    text="こんにちは。生成AI動画音声講座へようこそ。今日から一緒に学んでいきましょう。",
    voice_id="pNInz6obpgDQGcFmaJgB",  # Adam (多言語対応)
    model_id="eleven_multilingual_v2",
    output_format="mp3_44100_128",
)

# 保存
os.makedirs("output", exist_ok=True)
output_path = "output/hello_japanese.mp3"
with open(output_path, "wb") as f:
    for chunk in audio:
        f.write(chunk)

print(f"保存完了: {output_path}")
```

実行:

```bash
python elevenlabs_hello.py
# output/hello_japanese.mp3 が生成されれば成功
```

**確認ポイント**:
- ファイルサイズが 0 でないか
- 再生して日本語が正しく発音されているか
- ElevenLabs ダッシュボードで残りクレジットを確認

---

## トラブルシューティング

| 症状 | 原因 | 対処 |
|------|------|------|
| ComfyUI が起動しない | Python バージョン不一致 | `python --version` で 3.10+ 確認 |
| モデル読み込みエラー | ファイルが壊れている | 再ダウンロード |
| `ModuleNotFoundError` | venv が有効化されていない | `source venv/bin/activate` |
| API 401 エラー | キーが間違っている | `.env` の値を再確認 |
| API 429 エラー | レート制限 | 数秒待って再試行 |
| Mac で MPS エラー | fp32 メモリ不足 | `--force-fp16` フラグを追加 |

---

## 本モジュール終了チェック

- [ ] ComfyUI が `http://127.0.0.1:8188` で起動する
- [ ] Flux で静止画 1 枚生成できた
- [ ] `.env` ファイルに API キーを設定した
- [ ] `.gitignore` に `.env` が含まれている
- [ ] `elevenlabs_hello.py` を実行し MP3 が保存された
