#!/bin/sh
# Home lab launcher for Linux and macOS.
#
#     sh start.sh [--port 8080] [--no-browser] ...
#
# Uses only shell builtins to find its own directory and a Python, so that a
# broken PATH produces the true error ("Python is missing") and not a
# misleading one about some helper program.

here=${0%/*}
[ "$here" = "$0" ] && here=.

for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1 &&
       "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
        # A packed labctl.pyz beside this script wins; otherwise run from the checkout.
        if [ -f "$here/labctl.pyz" ]; then
            exec "$py" "$here/labctl.pyz" "$@"
        fi
        exec "$py" "$here/launcher" "$@"
    fi
done

echo "Home lab needs Python 3.9 or newer, and none was found on PATH." >&2
echo "  Debian, Ubuntu:  sudo apt install python3" >&2
echo "  macOS:           xcode-select --install   (or https://www.python.org/downloads/)" >&2
exit 1
