# 交互式命令行客户端入口。加载 tokenizer，连接会话服务并在终端处理输入和输出。

"""Minimal interactive client: python -m memt_stack.inference.client --help."""

import argparse
import json
import os
import sys
from contextlib import nullcontext

from memt_stack.inference.client import (
    MemTClientError,
    MemTSession,
)
from memt_stack.inference.client.options import (
    add_connection_arguments,
    load_format,
    make_client,
    resolve_connection,
)
from memt_stack.inference.client.users import UserMemory


def _print_error(error, *, uncertain=False):
    print(
        json.dumps(
            {
                "error": str(error),
                "uncertain": uncertain or bool(getattr(error, "uncertain", False)),
            },
            ensure_ascii=False,
        ),
        file=sys.stderr,
        flush=True,
    )


def main(argv=None):
    arg_parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(arg_parser)
    arg_parser.add_argument(
        "--user", help="Save/restore this local experiment user's memory"
    )
    arg_parser.add_argument(
        "--state-dir",
        default=os.getenv("MEMT_CLIENT_STATE_DIR", "~/.local/state/memt-client"),
    )
    arg_parser.add_argument(
        "--load-state", help="Explicit server snapshot ID to restore"
    )
    arg_parser.add_argument(
        "--session-id",
        help="New server session ID (does not attach to an existing session)",
    )
    arg_parser.add_argument(
        "--enable-memory",
        action=argparse.BooleanOptionalAction,
        help="Commit unsaved past and current turns after the reply completes",
    )
    args = resolve_connection(arg_parser.parse_args(argv), arg_parser)
    print(
        "Commands: /read on|off, /commit, /save [name.safetensors], /load ID, "
        "/status, /reset, /quit. Other lines are chat messages.",
        file=sys.stderr,
    )
    try:
        chat_format, parser = load_format(args)
        client = make_client(args)
        user = (
            UserMemory(args.state_dir, args.user, args.url, chat_format.identity)
            if args.user
            else None
        )
        with user.locked() if user else nullcontext():
            return interact(args, client, chat_format, parser, user)
    except (MemTClientError, OSError, ValueError) as error:
        _print_error(error)
        return 1
    except KeyboardInterrupt:
        return 130


def interact(args, client, chat_format, parser, user=None):
    session = None
    try:
        state = args.load_state or (user.snapshot() if user else None)
        with MemTSession(
            client,
            chat_format,
            parser,
            session=args.session_id,
            state=state,
            user_id=args.user,
        ) as session:
            session.set_memory_read(args.memory_read == "on")
            print(
                json.dumps(
                    {**session.status(), "user": args.user, "restored_state": state},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            for line in sys.stdin:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                command, _, value = line.partition(" ")
                if command == "/quit" and not value:
                    break
                try:
                    if command == "/read" and value in {"on", "off"}:
                        result = session.set_memory_read(value == "on")
                    elif command == "/commit" and not value:
                        session.commit_history()
                        result = session.status()
                    elif command == "/save":
                        result = session.save_state(value or None)
                    elif command == "/load" and value:
                        result = session.load_state(value)
                    elif command == "/status" and not value:
                        result = session.status()
                    elif command == "/reset" and not value:
                        session.reset()
                        result = session.status()
                    elif line.startswith("/"):
                        raise ValueError("Unknown command or invalid arguments")
                    else:
                        result = session.chat(
                            line,
                            enable_memory=args.enable_memory,
                            return_dict=True,
                            max_new_tokens=args.max_new_tokens,
                            enable_thinking=args.thinking,
                            sampling={"temperature": args.temperature},
                        )
                    if user:
                        # Save only acknowledged writes. Read-only chats stay in
                        # local context until an explicit /commit or /save.
                        if command in {
                            "/commit",
                            "/save",
                            "/load",
                            "/reset",
                        } or result.get("memory_updated"):
                            result["user_snapshot"] = user.save(session)
                except (MemTClientError, ValueError) as error:
                    if session.uncertain or getattr(error, "uncertain", False):
                        raise
                    # A rejected command leaves this session usable. Let the user
                    # correct it without closing memory or replaying the operation.
                    _print_error(error)
                    continue
                print(json.dumps(result, ensure_ascii=False), flush=True)
            # Earlier writes already have snapshots; do not commit read-only
            # context merely because the user quits.
    except (MemTClientError, OSError, ValueError) as error:
        _print_error(error, uncertain=session is not None and session.uncertain)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
