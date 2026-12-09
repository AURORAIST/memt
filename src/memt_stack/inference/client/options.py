"""Shared connection profiles for the interactive client and experiments."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from memt_stack.inference.client import NativeClient, load_chat_format
from memt_stack.inference.client.native import DEFAULT_MAX_NEW_TOKENS
from memt_stack.inference.models.common.hf_config import MODEL_TYPES


def add_connection_arguments(parser):
    parser.add_argument("--config", type=Path, default=os.getenv("MEMT_CLIENT_CONFIG"))
    parser.add_argument("--profile", help="Named connection in --config")
    parser.add_argument("--url", help="Server URL; overrides MEMT_URL and the profile")
    parser.add_argument("--tokenizer", help="Local matching MemT tokenizer directory")
    parser.add_argument("--model", choices=tuple(MODEL_TYPES.values()))
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument(
        "--chat-template-kwargs", help="Chat template options as JSON"
    )
    encoding.add_argument("--deepseek-encoder", help="Trusted local encoding_dsv4.py")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--memory-read", choices=("on", "off"), default="on")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--thinking", action=argparse.BooleanOptionalAction, default=False
    )


def resolve_connection(args, parser):
    profile = {}
    if args.profile:
        if args.config is None:
            parser.error("--profile requires --config (or MEMT_CLIENT_CONFIG)")
        try:
            config_path = Path(args.config).expanduser().resolve()
            profile = json.loads(config_path.read_text())["profiles"][args.profile]
            if not isinstance(profile, dict):
                raise ValueError("profile must be an object")
            profile = dict(profile)
            for key in ("tokenizer", "deepseek_encoder"):
                if profile.get(key):
                    path = Path(profile[key]).expanduser()
                    profile[key] = str((config_path.parent / path).resolve())
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Cannot read profile {args.profile!r}: {error}")
    args.url = (
        args.url
        or os.getenv("MEMT_URL")
        or profile.get("url")
        or "http://127.0.0.1:30000"
    )
    for key in ("tokenizer", "model"):
        setattr(args, key, getattr(args, key) or profile.get(key))
        if not getattr(args, key):
            parser.error(f"--{key} is required without a matching profile value")
    if args.chat_template_kwargs is None and args.deepseek_encoder is None:
        args.chat_template_kwargs = profile.get("chat_template_kwargs")
        args.deepseek_encoder = profile.get("deepseek_encoder")
    if args.model not in MODEL_TYPES.values():
        parser.error("Unknown MemT model family")
    try:
        url = urlsplit(args.url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.query
            or url.fragment
            or url.username
            or url.password
        ):
            raise ValueError(
                "use an http(s) server URL without credentials, query or fragment"
            )
        if args.max_new_tokens < 1 or not 0 <= args.temperature <= 2:
            raise ValueError(
                "max-new-tokens must be positive; temperature must be in [0, 2]"
            )
        if isinstance(args.chat_template_kwargs, str):
            args.chat_template_kwargs = json.loads(args.chat_template_kwargs)
        if args.chat_template_kwargs is not None and not isinstance(
            args.chat_template_kwargs, dict
        ):
            raise ValueError("chat-template-kwargs must be a JSON object")
        if args.deepseek_encoder and args.chat_template_kwargs is not None:
            raise ValueError("choose a DeepSeek encoder or chat-template-kwargs")
        if args.deepseek_encoder and args.model != "memt-flash":
            raise ValueError("DeepSeek encoder requires --model memt-flash")
        if (
            args.model == "memt-flash"
            and args.chat_template_kwargs is None
            and not args.deepseek_encoder
        ):
            raise ValueError(
                "memt-flash requires --deepseek-encoder or --chat-template-kwargs"
            )
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    args.url = args.url.rstrip("/")
    return args


def load_format(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=False,
        tokenizer_type="deepseek_v4" if args.model == "memt-flash" else None,
    )
    return load_chat_format(
        args.tokenizer,
        tokenizer=tokenizer,
        chat_template_kwargs=args.chat_template_kwargs,
        chat_encoding_spec="auto" if args.deepseek_encoder else None,
        deepseek_encoder=args.deepseek_encoder,
    )


def make_client(args):
    return NativeClient(args.url, api_key=os.getenv("MEMT_API_KEY"))
