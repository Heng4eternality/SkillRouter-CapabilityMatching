from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Small DeepSeek API smoke test for JSON capability extraction.")
    parser.add_argument("--api_key_env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api_key_file", default="")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--base_url", default="https://api.deepseek.com/chat/completions")
    args = parser.parse_args()

    key = os.environ.get(args.api_key_env)
    if not key and args.api_key_file:
        key_path = Path(args.api_key_file)
        if key_path.exists():
            key = key_path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"Set {args.api_key_env} or pass --api_key_file.")

    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": 'Return {"capabilities":["parse stl"]}'},
        ],
        "temperature": 0,
        "max_tokens": 80,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        args.base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            print("STATUS", response.status)
            print(response.read().decode("utf-8")[:1000])
    except urllib.error.HTTPError as exc:
        print("HTTPERROR", exc.code)
        print(exc.read().decode("utf-8")[:1000])
    except Exception as exc:
        print("ERROR", type(exc).__name__, str(exc)[:500])


if __name__ == "__main__":
    main()
