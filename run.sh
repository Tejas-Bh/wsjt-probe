#!/bin/sh
python3 probe.py config.toml &
sleep 10800
killall python3
