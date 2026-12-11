#!/bin/bash
# Atlas Data Hub: stop it and remove the app. Your delivered data, run history and Keychain keys stay
# unless you add --all (which also removes the run history; keys are removed from the Keychain too).
LABEL="com.atlas.datahub"
DATA="$HOME/Library/Application Support/Atlas Data Hub"
launchctl bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
rm -rf "$DATA/app"
echo "Stopped and removed the app."
if [ "${1:-}" = "--all" ]; then
  rm -rf "$DATA"
  for k in app_identifier client_id client_secret bearer_token; do
    security delete-generic-password -s "Atlas Data Hub" -a "$k" >/dev/null 2>&1 || true
  done
  echo "Also removed the run history and the keys. Delivered files in your Drive folder were not touched."
else
  echo "Run history ($DATA) and keys were kept. Delivered files in your Drive folder were not touched."
fi
