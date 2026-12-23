#!/bin/sh
# usage: run.sh <script.py> [args]   (Playwright from the notes venv, browsers from pw_browsers)
N=/Users/jonfroehlich/Git/labeler-wt/p252-notes
cd "$(dirname "$0")" && PLAYWRIGHT_BROWSERS_PATH=$N/pw_browsers exec $N/venv/bin/python "$@"
