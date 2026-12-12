# 一键管理：定时采集 + 日报 + 网页服务（macOS launchd）。运行 make 查看说明。
#
#   make start                          安装并启动定时任务和网页服务
#   make start REPORTS_DIR=~/btc-reports LAN=1 PORT=8686

PY          := .venv/bin/python
REPORTS_DIR ?=
LAN         ?= 0
PORT        ?= 8686

# 支持 ~/ 开头和相对路径，统一转成绝对路径（launchd 里没有当前目录）
REPORTS_ABS   := $(if $(strip $(REPORTS_DIR)),$(abspath $(patsubst ~/%,$(HOME)/%,$(strip $(REPORTS_DIR)))))
SCHEDULE_ARGS := $(if $(REPORTS_ABS),--reports-dir "$(REPORTS_ABS)")
WEB_ARGS      := $(if $(filter 1 yes true,$(LAN)),--lan) --port $(PORT)
TODAY_LOG      = data/logs/collect-$(shell date +%Y-%m-%d).log

.DEFAULT_GOAL := help
.PHONY: help install start stop restart status run report logs open

help: ## 显示本说明
	@echo "用法：make <命令> [REPORTS_DIR=目录] [LAN=1] [PORT=8686]"
	@echo
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  make %-9s %s\n", $$1, $$2}'
	@echo
	@echo "变量：REPORTS_DIR 日报输出目录（默认 data/reports/）；LAN=1 允许局域网设备访问网页；PORT 网页端口"

install: $(PY) ## 创建虚拟环境并安装依赖

$(PY):
	python3 -m venv .venv
	$(PY) -m pip install -e .

start: $(PY) ## 一键启动：定时采集 + 日报（每天 11:30、23:30）+ 常驻网页服务
	@scripts/schedule.sh install $(SCHEDULE_ARGS)
	@scripts/web_service.sh install $(WEB_ARGS)
	@echo
	@echo "已启动。立即采集一次并生成日报：make run"

stop: ## 停止并卸载定时任务和网页服务（数据和报告保留）
	@scripts/schedule.sh uninstall
	@scripts/web_service.sh uninstall

restart: ## 重启网页服务（改了网页代码后用）
	@scripts/web_service.sh restart

status: ## 查看定时任务和网页服务状态
	@echo "定时任务："; scripts/schedule.sh status
	@echo "网页服务："; scripts/web_service.sh status

run: ## 让定时任务立即在后台跑一次（采集 → 计算 → 日报），进度看 make logs
	@scripts/schedule.sh run

report: $(PY) ## 前台只重新生成今天的日报（不采集），输出到 REPORTS_DIR
	@$(if $(REPORTS_ABS),BTC_REPORTS_DIR="$(REPORTS_ABS)") $(PY) -m btc_analyze report -q && echo "日报已生成"

logs: ## 实时查看今天的采集日志（Ctrl+C 退出）
	@touch $(TODAY_LOG) && tail -n 40 -f $(TODAY_LOG)

open: ## 在浏览器打开网页
	@open http://localhost:$(PORT)/
