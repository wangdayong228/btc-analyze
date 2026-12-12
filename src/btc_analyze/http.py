"""Shared HTTP session with retry and raw-response archiving."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from btc_analyze import config

_session: requests.Session | None = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=1.0,
            # 429/418 是限频或封禁，重试只会更糟，交给调用方处理
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        # FRED 会断开不以已知客户端开头的 User-Agent，所以保留 requests 默认值作为前缀
        s.headers["User-Agent"] = f"{requests.utils.default_user_agent()} {config.USER_AGENT}"
        _session = s
    return _session


def get(url: str, params: dict[str, Any] | None = None) -> requests.Response:
    resp = session().get(url, params=params, timeout=config.HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    return get(url, params).json()


def archive_raw(source: str, name: str, payload: Any) -> None:
    """Save a raw response under data/raw/<UTC date>/<source>/<name>.json.gz."""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = config.RAW_DIR / day / source / f"{name}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
