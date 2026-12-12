#!/bin/zsh
# 管理常驻网页服务（macOS launchd）：登录后自动启动，退出后自动重启。
#   scripts/web_service.sh install [--lan] [--port N]  安装并启动；--lan 允许局域网其他设备访问（默认只限本机）
#   scripts/web_service.sh uninstall                    停止并删除
#   scripts/web_service.sh status                       查看状态
#   scripts/web_service.sh restart                      重启（改了网页代码后用）
#
# 网页数据由每日任务（report）导出到 data/site/，服务本身只读这些文件，不连接数据库。
set -eu

LABEL="com.btc-analyze.web"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DOMAIN="gui/$(id -u)"

case "${1:-}" in
  install)
    shift
    HOST="127.0.0.1"; PORT="8686"
    while [ $# -gt 0 ]; do
      case "$1" in
        --lan) HOST="0.0.0.0" ;;
        --port) PORT="$2"; shift ;;
        *) echo "未知参数 $1" >&2; exit 2 ;;
      esac
      shift
    done
    mkdir -p "$PROJECT_DIR/data/logs" "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PROJECT_DIR/.venv/bin/python</string>
    <string>-m</string>
    <string>btc_analyze</string>
    <string>serve</string>
    <string>--host</string>
    <string>$HOST</string>
    <string>--port</string>
    <string>$PORT</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$PROJECT_DIR</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>10</integer>
  <key>StandardOutPath</key>
  <string>$PROJECT_DIR/data/logs/web.out.log</string>
  <key>StandardErrorPath</key>
  <string>$PROJECT_DIR/data/logs/web.err.log</string>
  <key>ProcessType</key>
  <string>Background</string>
</dict>
</plist>
EOF
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    # bootout 是异步的：等旧服务完全退出再加载，否则 bootstrap 会报 Input/output error
    for _ in {1..20}; do launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break; sleep 0.5; done
    launchctl bootstrap "$DOMAIN" "$PLIST"
    echo "已安装：$PLIST"
    echo "打开 http://localhost:$PORT/"
    if [ "$HOST" = "0.0.0.0" ]; then
      IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
      [ -n "$IP" ] && echo "局域网内其他设备：http://$IP:$PORT/"
    fi
    ;;
  uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "已卸载"
    ;;
  status)
    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "^\s+state|last exit code|pid =|runs" || echo "未安装"
    ;;
  restart)
    launchctl kickstart -k "$DOMAIN/$LABEL"
    echo "已重启"
    ;;
  *)
    echo "用法: $0 install [--lan] [--port N]|uninstall|status|restart" >&2
    exit 2
    ;;
esac
