#!/bin/bash
# One-time setup for Fantasy Model. Double-click this file.
cd "$(dirname "$0")" || exit 1
echo "=== Fantasy Model install ==="

if ! python3 -c 'print(1)' >/dev/null 2>&1; then
  echo "Python isn't installed yet. A window will ask to install Apple's developer tools (they include Python)."
  echo "Click Install, wait for it to finish, then double-click install.command again."
  xcode-select --install >/dev/null 2>&1
  read -n 1 -s -r -p "Press any key to close."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating a private Python environment..."
  python3 -m venv .venv || { echo "Could not create the environment."; read -n 1 -s -r; exit 1; }
fi

echo "Installing packages (about a minute)..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -q -r requirements.txt || { echo "Package install failed. Check your internet connection and try again."; read -n 1 -s -r; exit 1; }

# Let macOS open the app without the "could not verify" warning, and make sure it can run.
xattr -dr com.apple.quarantine . 2>/dev/null
chmod +x "Fantasy Model.app/Contents/MacOS/launcher" install.command 2>/dev/null

echo
echo "All set. Opening Fantasy Model in your browser..."
echo "From now on, double-click 'Fantasy Model' (you can drag it to your Dock)."
open "Fantasy Model.app"
sleep 2
