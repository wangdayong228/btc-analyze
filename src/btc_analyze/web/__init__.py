"""网页服务：report 结束后把历史分数与日报导出为 JSON（data/site/），serve 命令提供网页。

网页服务只读 data/site/ 下的文件，不连接 DuckDB，因此不会和定时任务争用数据库锁。
"""
