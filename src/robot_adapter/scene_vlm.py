"""scene_vlm — 一人称カメラの 1 枚を VLM に見せて所見を返す共通の関数。

対話の `_analyze_scene`(look_around・初回スキャン) と yolo.bat の VLM ボタンが同じモデル・同じ指示で
呼ぶよう、対話の中から取り出した。結果は参考で、
部長の位置・向きの根拠にはしない。
"""
from __future__ import annotations

import json
import urllib.request

SCENE_MODEL = "gpt-4o"
SCENE_PROMPT = (
    "これはロボット店長の一人称視点カメラ映像です。"
    "部長のおおよその位置と向きは別系統（同じ映像からの"
    "視覚推定）で扱っているので、座標や距離の推測は不要です。"
    "映像からしか分からないことだけを"
    "日本語1〜2文で: 部長の仕草・表情・持ち物、通路を塞ぐ物や"
    "床の異常など、対話や移動に影響する特記事項。"
    "なければ「特記事項なし」とだけ答えてください。"
)


def describe_scene(jpeg_b64: str, api_key: str, timeout: float = 10.0) -> str:
    """ブロッキング。失敗は例外で返す(呼び出し側が文言にする)。"""
    payload = {
        "model": SCENE_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}},
                {"type": "text", "text": SCENE_PROMPT},
            ],
        }],
        "max_tokens": 200,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]
