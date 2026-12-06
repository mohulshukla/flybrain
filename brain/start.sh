#!/bin/zsh
# Start the dog link (dogd) and the control panel fully detached, logging to brain/logs/.
B=/Users/mohulshukla/Desktop/biocompute/brain
pkill -f "brain/dogd.py"; pkill -f "brain/panel.py"; sleep 1
cd /Users/mohulshukla/Desktop/biocompute/starter-kit
nohup uv run flybrain-bittle ble-run -- uv run python $B/dogd.py ${1:-BittleB0} > $B/logs/dogd.log 2>&1 < /dev/null &!
nohup python3 $B/panel.py > $B/logs/panel.log 2>&1 < /dev/null &!
echo started
