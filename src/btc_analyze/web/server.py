"""网页服务：只提供 static/ 下的页面和 data/site/ 下导出的 JSON，不连接数据库。"""

from __future__ import annotations

import logging
import posixpath
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from btc_analyze.web.export import SITE_DIR

STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("btc_analyze.web")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, site_dir: Path = SITE_DIR, **kw):
        self.site_dir = site_dir
        super().__init__(*args, directory=str(STATIC_DIR), **kw)

    def translate_path(self, path: str) -> str:
        path = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
        parts = [p for p in posixpath.normpath(path).split("/") if p and p not in (".", "..")]
        if parts and parts[0] == "data":
            base, parts = self.site_dir, parts[1:]
        else:
            base = STATIC_DIR
        return str(base.joinpath(*parts)) if parts else str(base)

    def end_headers(self) -> None:
        # 数据每天更新，页面和 JSON 都不让浏览器长期缓存
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def list_directory(self, path):  # 不列目录
        self.send_error(404)
        return None

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s %s", self.address_string(), fmt % args)


def serve(host: str = "127.0.0.1", port: int = 8686, site_dir: Path = SITE_DIR) -> None:
    httpd = ThreadingHTTPServer((host, port), partial(Handler, site_dir=site_dir))
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    log.info("网页服务已启动：http://%s:%d/（数据目录 %s）", shown, port, site_dir)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
