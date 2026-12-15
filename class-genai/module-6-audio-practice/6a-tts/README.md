# 6a. TTS 実習 (2.5h)

## 学習目標

- ElevenLabs / Minimax Speech / VOICEVOX の 3 系統を同じ台本で生成し、品質差を体感する
- ボイスクローン (Instant Voice Clone) の基本フローを実装できる
- ストリーミング再生を実装し、低レイテンシ TTS のユースケースを理解する

---

## 練習台本 — `script.txt`

```
東京の夜景は、世界で最も美しいもののひとつです。
スカイツリーの光が隅田川に映り込み、街全体が宝石のように輝きます。
生成AIの力で、その瞬間を永遠に残すことができる時代が来ました。
```

---

## 6a-1. ElevenLabs (60min) — `elevenlabs_tts.py`

### 基本的な TTS

```python
# elevenlabs_tts.py
import os
from pathlib import Path
from dotenv import load_dotenv
from elevenlabs import ElevenLabs, VoiceSettings

load_dotenv()

client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

SCRIPT = Path("script.txt").read_text(encoding="utf-8")

def basic_tts(
    text: str = SCRIPT,
    voice_id: str = "pNInz6obpgDQGcFmaJgB",  # Adam (multilingual)
    output_path: str = "output/elevenlabs_out.mp3",
) -> str:
    """基本的な TTS 生成"""
    audio = client.text_to_speech.convert(
        text=text,
        voice_id=voice_id,
        model_id="eleven_multilingual_v2",
        voice_settings=VoiceSettings(
            stability=0.5,          # 0: 多様/感情豊か 〜 1: 安定/単調
            similarity_boost=0.75,  # 0: 自由 〜 1: 元の声に忠実
            style=0.0,              # 0: 普通 〜 1: 誇張 (v2以上のみ)
            use_speaker_boost=True,
        ),
        output_format="mp3_44100_128",
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        for chunk in audio:
            f.write(chunk)
    print(f"保存: {output_path}")
    return output_path
```

### 日本語音声の選び方

利用可能な多言語ボイスを確認する:

```python
def list_multilingual_voices():
    """日本語対応の多言語ボイスを一覧表示"""
    voices = client.voices.get_all()
    for v in voices.voices:
        labels = v.labels or {}
        if labels.get("language") in ("Japanese", "Multilingual", None):
            print(f"ID: {v.voice_id} | 名前: {v.name} | ラベル: {labels}")

list_multilingual_voices()
```

**推奨ボイス ID** (2025年5月時点):
```
pNInz6obpgDQGcFmaJgB - Adam (男性・落ち着き)
EXAVITQu4vr4xnSDxMaL - Sarah (女性・プロフェッショナル)
```
> 最新ボイスは ElevenLabs ダッシュボードで確認してください。

### ボイスクローン (Instant Voice Clone)

```python
def voice_clone_and_tts(
    audio_sample_path: str,    # 1分以上の WAV/MP3 が推奨
    clone_name: str = "MyVoice",
    text: str = SCRIPT,
    output_path: str = "output/cloned_voice.mp3",
) -> str:
    """音声サンプルからボイスクローンを作成して TTS"""
    # 1. クローンボイスを作成
    with open(audio_sample_path, "rb") as f:
        cloned_voice = client.clone(
            name=clone_name,
            description="テスト用クローン",
            files=[f],
        )
    print(f"クローン作成: voice_id={cloned_voice.voice_id}")

    # 2. クローンボイスで TTS
    return basic_tts(text=text, voice_id=cloned_voice.voice_id, output_path=output_path)
```

**注意**: クローンに使う音声は必ず「本人の声」または「同意を得た声」を使用してください (Module 5-5 参照)。

### ストリーミング再生

```python
import io
import threading

def streaming_tts(
    text: str = SCRIPT,
    voice_id: str = "pNInz6obpgDQGcFmaJgB",
) -> None:
    """生成しながらリアルタイム再生 (低レイテンシ)"""
    try:
        import pyaudio
    except ImportError:
        print("pip install pyaudio が必要です")
        return

    audio_stream = client.text_to_speech.stream(
        text=text,
        voice_id=voice_id,
        model_id="eleven_multilingual_v2",
        output_format="pcm_24000",
    )

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=24000, output=True)
    print("再生中...")
    for chunk in audio_stream:
        if chunk:
            stream.write(chunk)
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("再生完了")


if __name__ == "__main__":
    basic_tts()
```

---

## 6a-2. Minimax Speech (45min) — `minimax_tts.py`

### REST API 認証と基本 TTS

```python
# minimax_tts.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("MINIMAX_API_KEY")
GROUP_ID = os.getenv("MINIMAX_GROUP_ID")
BASE_URL = "https://api.minimax.chat/v1"

SCRIPT = open("script.txt", encoding="utf-8").read()


def tts(
    text: str = SCRIPT,
    voice_id: str = "Japanese_Female_1",  # 利用可能なIDは API ドキュメントで確認
    output_path: str = "output/minimax_out.mp3",
    speed: float = 1.0,
    volume: float = 1.0,
    pitch: int = 0,
) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "speech-02",
        "text": text,
        "stream": False,
        "voice_setting": {
            "voice_id": voice_id,
            "speed": speed,
            "vol": volume,
            "pitch": pitch,
        },
        "audio_setting": {
            "sample_rate": 32000,
            "bitrate": 128000,
            "format": "mp3",
            "channel": 1,
        },
    }

    resp = requests.post(f"{BASE_URL}/t2a_v2?GroupId={GROUP_ID}", headers=headers, json=payload)
    resp.raise_for_status()

    data = resp.json()
    if "audio" not in data.get("data", {}):
        raise ValueError(f"音声データなし: {data}")

    import base64
    audio_bytes = base64.b64decode(data["data"]["audio"])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    print(f"保存: {output_path}")
    return output_path


def tts_with_emotion(
    text: str,
    emotion: str = "happy",  # happy, sad, angry, fearful, disgusted, surprised
    output_path: str = "output/minimax_emotion.mp3",
) -> str:
    """感情パラメータ付き TTS"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "speech-02",
        "text": text,
        "voice_setting": {
            "voice_id": "Japanese_Female_1",
            "emotion": emotion,
        },
        "audio_setting": {"format": "mp3"},
    }
    resp = requests.post(f"{BASE_URL}/t2a_v2?GroupId={GROUP_ID}", headers=headers, json=payload)
    resp.raise_for_status()
    import base64
    audio_bytes = base64.b64decode(resp.json()["data"]["audio"])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    print(f"感情 [{emotion}] 保存: {output_path}")
    return output_path


if __name__ == "__main__":
    tts()
    # 感情違いで同じ文章を比較
    for emotion in ["happy", "sad", "fearful"]:
        tts_with_emotion("今日の天気は晴れです。", emotion=emotion,
                         output_path=f"output/minimax_{emotion}.mp3")
```

---

## 6a-3. VOICEVOX / AivisSpeech (45min) — `voicevox_local.py`

### ローカルサーバーの起動

**VOICEVOX のダウンロードとインストール**:
```
1. https://voicevox.hiroshiba.jp/ からインストーラーをダウンロード
2. インストール後、アプリを起動
3. 起動すると http://localhost:50021 で HTTP API が起動
```

**AivisSpeech の場合**:
```
同様に https://aivis-project.com/ からインストール
デフォルトポート: http://localhost:10101
```

### キャラクター一覧の取得

```python
import requests

# VOICEVOX
speakers_resp = requests.get("http://localhost:50021/speakers")
speakers = speakers_resp.json()
for speaker in speakers:
    for style in speaker["styles"]:
        print(f"ID: {style['id']:3d} | {speaker['name']} ({style['name']})")
```

出力例:
```
ID:   1 | 四国めたん (ノーマル)
ID:   2 | 四国めたん (あまあま)
ID:   3 | ずんだもん (ノーマル)
...
```

### TTS の実装

```python
# voicevox_local.py
import requests
import os
from pathlib import Path

VOICEVOX_BASE = "http://localhost:50021"
AIVISSPEECH_BASE = "http://localhost:10101"

SCRIPT = Path("script.txt").read_text(encoding="utf-8")


def voicevox_tts(
    text: str = SCRIPT,
    speaker_id: int = 3,        # ずんだもん(ノーマル) = 3
    speed: float = 1.0,
    pitch: float = 0.0,
    intonation: float = 1.0,
    output_path: str = "output/voicevox_out.wav",
    base_url: str = VOICEVOX_BASE,
) -> str:
    # Step 1: 音声クエリ (テキスト → 発音情報) の生成
    query_resp = requests.post(
        f"{base_url}/audio_query",
        params={"text": text, "speaker": speaker_id},
    )
    query_resp.raise_for_status()
    audio_query = query_resp.json()

    # パラメータ調整
    audio_query["speedScale"] = speed
    audio_query["pitchScale"] = pitch
    audio_query["intonationScale"] = intonation

    # Step 2: 音声合成 (発音情報 → WAV)
    synthesis_resp = requests.post(
        f"{base_url}/synthesis",
        params={"speaker": speaker_id},
        json=audio_query,
    )
    synthesis_resp.raise_for_status()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(synthesis_resp.content)
    print(f"保存: {output_path} ({len(synthesis_resp.content):,} bytes)")
    return output_path


def aivisspeech_tts(
    text: str = SCRIPT,
    speaker_id: int = 888753760,  # AivisSpeech のスピーカーID (要確認)
    output_path: str = "output/aivisspeech_out.wav",
) -> str:
    """AivisSpeech は VOICEVOX 互換 API"""
    return voicevox_tts(
        text=text,
        speaker_id=speaker_id,
        output_path=output_path,
        base_url=AIVISSPEECH_BASE,
    )


def compare_all(text: str = SCRIPT) -> None:
    """3ツールで同じ台本を生成して比較"""
    print("=== VOICEVOX (ずんだもん) ===")
    voicevox_tts(text, speaker_id=3, output_path="output/voicevox_zundamon.wav")

    print("=== VOICEVOX (四国めたん) ===")
    voicevox_tts(text, speaker_id=1, output_path="output/voicevox_metan.wav")

    print("=== AivisSpeech ===")
    try:
        aivisspeech_tts(text, output_path="output/aivisspeech_out.wav")
    except requests.exceptions.ConnectionError:
        print("AivisSpeech が起動していません。起動後に再実行してください。")


if __name__ == "__main__":
    compare_all()
```

### キャラ別ライセンスの読み方

```
確認すべき項目:
1. 商用利用: 可 / 不可 / 条件付き
2. クレジット表記: 必要か
3. 18禁コンテンツへの使用: 不可の場合が多い
4. 改変・モーフィング: 条件あり

確認先: キャラクターの配布元サイトの「利用規約」「使用許諾」
例: ずんだもん → https://zunko.jp/con_voice.html
```

---

## 成果物チェックリスト

- [ ] ElevenLabs で `output/elevenlabs_out.mp3` を生成した
- [ ] Minimax で `output/minimax_out.mp3` を生成した
- [ ] VOICEVOX で `output/voicevox_out.wav` を生成した
- [ ] 3 ファイルを聴き比べて品質の違いをメモした
- [ ] ボイスクローンのコードを読んで動作原理を理解した
