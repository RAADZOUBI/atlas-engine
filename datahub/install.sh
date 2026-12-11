#!/bin/bash
# Atlas Data Hub: install or update on this Mac. Run once:  bash ~/Downloads/atlas-data-hub/install.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
DATA="$HOME/Library/Application Support/Atlas Data Hub"
APP="$DATA/app"
LABEL="com.atlas.datahub"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/Atlas Data Hub.log"
PORT=8765

[ "$(uname)" = "Darwin" ] || { echo "This installer is for macOS."; exit 1; }

PY=""
for c in /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  if [ -x "$c" ] && "$c" -c 'import sys, sqlite3; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.9 or newer wasn't found."
  echo "Run:  xcode-select --install   (Apple's free command line tools), then run this installer again."
  exit 1
fi
echo "Python: $PY ($("$PY" -V 2>&1))"

mkdir -p "$APP" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
rm -rf "$APP/hub.new"
cp -R "$SRC/hub" "$APP/hub.new"
rm -rf "$APP/hub"
mv "$APP/hub.new" "$APP/hub"
find "$APP/hub" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "App copied to: $APP"

launchctl bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>$PY</string><string>-m</string><string>hub</string></array>
  <key>WorkingDirectory</key><string>$APP</string>
  <key>EnvironmentVariables</key><dict><key>ATLAS_HUB_PORT</key><string>$PORT</string><key>PYTHONUNBUFFERED</key><string>1</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict></plist>
PL
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Started; it will start again by itself whenever you log in."

for i in $(seq 1 40); do
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then
    open "http://127.0.0.1:$PORT/#home"
    echo
    echo "Atlas Data Hub is running: http://127.0.0.1:$PORT"
    echo "Next: follow the 4 setup steps on the Home page (start with Connect: paste your Access Token)."
    exit 0
  fi
  sleep 0.5
done
echo "It didn't answer yet. Look at the log:  tail -50 \"$LOG\""
exit 1
