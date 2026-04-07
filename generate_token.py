"""
生成 LiveKit access token（用于浏览器客户端连接）。

用法示例：
  export LIVEKIT_API_KEY="xxx"
  export LIVEKIT_API_SECRET="yyy"
  python3 generate_token.py --room test-room --identity user-1
"""

from __future__ import annotations

import argparse
import warnings

# 抑制 JWT 的 InsecureKeyLengthWarning，避免混入 token 输出（start_components.sh 用 2>&1 捕获）
warnings.filterwarnings("ignore", module="jwt")

from livekit.api.access_token import AccessToken, VideoGrants
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", required=True, help="房间名（必须与服务端/你要加入的房间一致）")
    parser.add_argument("--identity", required=True, help="参与者 identity（每个客户端唯一）")
    parser.add_argument("--name", default=None, help="显示名（可选）")
    args = parser.parse_args()

    token = (
        AccessToken()
        .with_identity(args.identity)
        .with_kind("standard")
        .with_name(args.name or args.identity)
        .with_grants(
            VideoGrants(
                room=args.room,
                room_join=True,
            )
        )
        .to_jwt()
    )

    out_path = Path(__file__).parent / "logs" / "token.jwt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(token, encoding="utf-8")
    print(token, end="")  # 供 start_components.sh 等脚本通过 stdout 捕获


if __name__ == "__main__":
    main()

