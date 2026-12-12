#!/bin/zsh
# 管理 macOS launchd 定时任务。
#   scripts/schedule.sh install [--reports-dir DIR]
#                                  安装并启用（每天 11:30、23:30 本地时间各运行一次）；
#                                  --reports-dir 把日报写到指定目录（默认 data/reports/）
#   scripts/schedule.sh uninstall  停用并删除
#   scripts/schedule.sh status     查看任务状态
#   scripts/schedule.sh run        立即触发一次
#
# 11:30（UTC+8）= UTC 03:30，在 bitcoin-data.com 每日 03:00 UTC 更新之后。
# 23:30 是补跑：Mac 在 11:30 关机或休眠时，由这次补上；重复运行是幂等的。
# 休眠错过的时间点会在唤醒后补跑一次；关机期间错过的不会补跑。
set -eu

LABEL="com.btc-analyze.collect"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DOMAIN="gui/$(id -u)"

case "${1:-}" in
  install)
    shift
    REPORTS_DIR=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --reports-dir) REPORTS_DIR="${2:?--reports-dir 需要一个目录}"; shift ;;
        *) echo "未知参数 $1" >&2; exit 2 ;;
      esac
      shift
    done
    ENV_XML=""
    if [ -n "$REPORTS_DIR" ]; then
      REPORTS_DIR="${REPORTS_DIR/#\~/$HOME}"
      mkdir -p "$REPORTS_DIR"
      REPORTS_DIR="$(cd "$REPORTS_DIR" && pwd)"   # launchd 里没有当前目录的概念，必须是绝对路径
      ESCAPED="$(printf '%s' "$REPORTS_DIR" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')"
      ENV_XML="  <key>EnvironmentVariables</key>
  <dict>
    <key>BTC_REPORTS_DIR</key>
    <string>$ESCAPED</string>
  </dict>"
    fi
    chmod +x "$PROJECT_DIR/scripts/daily_collect.sh"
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
    <string>/bin/zsh</string>
    <string>$PROJECT_DIR/scripts/daily_collect.sh</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$PROJECT_DIR</string>
$ENV_XML
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Hour</key><integer>11</integer><key>Minute</key><integer>30</integer></dict>
    <dict><key>Hour</key><integer>23</integer><key>Minute</key><integer>30</integer></dict>
  </array>
  <key>StandardOutPath</key>
  <string>$PROJECT_DIR/data/logs/launchd.out.log</string>
  <key>StandardErrorPath</key>
  <string>$PROJECT_DIR/data/logs/launchd.err.log</string>
  <key>ProcessType</key>
  <string>Background</string>
</dict>
</plist>
EOF
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    echo "已安装：$PLIST"
    echo "日报目录：${REPORTS_DIR:-$PROJECT_DIR/data/reports（默认）}"
    ;;
  uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "已卸载"
    ;;
  status)
    if ! launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then echo "未安装"; exit 0; fi
    launchctl print "$DOMAIN/$LABEL" | grep -E "state|last exit code|runs"
    DIR="$(/usr/libexec/PlistBuddy -c 'Print :EnvironmentVariables:BTC_REPORTS_DIR' "$PLIST" 2>/dev/null || true)"
    echo "\t日报目录 = ${DIR:-$PROJECT_DIR/data/reports（默认）}"
    ;;
  run)
    launchctl kickstart "$DOMAIN/$LABEL"
    echo "已触发，日志见 $PROJECT_DIR/data/logs/"
    ;;
  *)
    echo "用法: $0 install [--reports-dir DIR]|uninstall|status|run" >&2
    exit 2
    ;;
esac
