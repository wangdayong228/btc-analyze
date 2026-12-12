#!/bin/zsh
# 每日采集：由 launchd 定时调用，也可以手动运行。
# 日志写入 data/logs/collect-YYYY-MM-DD.log，保留 60 天。
set -u

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$PROJECT_DIR/data/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/collect-$(date +%Y-%m-%d).log"

cd "$PROJECT_DIR" || exit 1
{
  echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') collect start ====="
  "$PROJECT_DIR/.venv/bin/python" -m btc_analyze collect
  code=$?
  echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') collect end, exit=$code ====="
  # 个别数据源失败时仍然计算，用已有数据更新指标
  "$PROJECT_DIR/.venv/bin/python" -m btc_analyze compute -q
  compute_code=$?
  echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') compute end, exit=$compute_code ====="
  # 结构识别 + 打分 + 每日报告（data/reports/<日期>.md）
  "$PROJECT_DIR/.venv/bin/python" -m btc_analyze report -q
  structure_code=$?
  echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') report end, exit=$structure_code ====="
  [ $code -eq 0 ] && code=$compute_code
  [ $code -eq 0 ] && code=$structure_code
} >> "$LOG_FILE" 2>&1

find "$LOG_DIR" -name 'collect-*.log' -mtime +60 -delete 2>/dev/null
exit $code
