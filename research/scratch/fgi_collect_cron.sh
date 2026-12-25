#!/usr/bin/env bash
# 恐贪指数官方面板每日采集(服务器 cron 入口)
# 产物: /home/ubuntu/fgi-tuning/data/official_panel.csv + official_raw/
# 日志: /home/ubuntu/fgi-tuning/logs/collect.log
set -euo pipefail
DIR=/home/ubuntu/fgi-tuning
LOCK=$DIR/.collect.lock
PY=/opt/etf-coef-server/.venv/bin/python

exec 9>"$LOCK"
flock -n 9 || { echo "$(date '+%F %T') 已有采集在运行,跳过"; exit 0; }

cd "$DIR"
echo "$(date '+%F %T') ===== collect start =====" >> "$DIR/logs/collect.log"
FGI_ROOT="$DIR" "$PY" collect_site.py >> "$DIR/logs/collect.log" 2>&1 \
  && echo "$(date '+%F %T') ===== ok =====" >> "$DIR/logs/collect.log" \
  || echo "$(date '+%F %T') ===== FAILED =====" >> "$DIR/logs/collect.log"