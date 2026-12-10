"""启动控制面服务：python -m memt_stack.state_service --db ./memt-state.db"""

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .auth import load_api_keys


def _read_keys(args):
    if args.api_keys:
        return args.api_keys
    if args.api_keys_file:
        return Path(args.api_keys_file).read_text(encoding="utf-8")
    return os.environ.get("MEMT_STATE_API_KEYS", "")


def main(argv=None):
    parser = argparse.ArgumentParser(description="MemT 多用户状态管理控制面")
    parser.add_argument(
        "--db", default=os.environ.get("MEMT_STATE_DB", "memt-state.db")
    )
    parser.add_argument("--host", default=os.environ.get("MEMT_STATE_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("MEMT_STATE_PORT", "8098"))
    )
    parser.add_argument("--api-keys", help="JSON 字符串：token -> {id, role}")
    parser.add_argument("--api-keys-file", help="包含 API key JSON 的文件")
    args = parser.parse_args(argv)

    keys = load_api_keys(_read_keys(args))
    if not keys:
        print(
            "warning: no API keys configured; all /v1 requests will return 401",
            file=sys.stderr,
        )
    app = create_app(db_path=args.db, api_keys=keys)
    print(f"MemT state service on http://{args.host}:{args.port} db={args.db}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
