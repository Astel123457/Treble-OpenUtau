#!/usr/bin/env bash
# Treble NLSF launcher (Linux). Double-click the "Treble NLSF" icon in the
# application launcher (installed/updated here on first run), or run this
# script from a terminal. All checking/asking happens in launch.py; when it
# needs to ask something and there is no console, it re-opens itself in a
# terminal so the question is visible.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"

# Keep the application-launcher icon pointing at THIS script (rewrite when the
# content differs, so renaming the script keeps the icon working).
DESKTOP_DIR="$HOME/.local/share/applications"
DESKTOP="$DESKTOP_DIR/treble-nlsf.desktop"
mkdir -p "$DESKTOP_DIR"
cat > "$DESKTOP.tmp" <<EOF
[Desktop Entry]
Type=Application
Name=Treble NLSF
Comment=Real-time nonlinear source-filter voice simulator
Exec=$SELF
Icon=$HERE/treble-clef.png
Terminal=false
Categories=AudioVideo;Audio;Music;
EOF
if ! cmp -s "$DESKTOP.tmp" "$DESKTOP" 2>/dev/null; then
    mv "$DESKTOP.tmp" "$DESKTOP"
    update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
else
    rm -f "$DESKTOP.tmp"
fi

# Editors/shells sometimes inject a library path that shadows the system
# libstdc++ and breaks Qt/audio startup; drop it in that case only.
case "${LD_LIBRARY_PATH:-}" in
    *vscode*|*Code*|*VSCODE*) unset LD_LIBRARY_PATH ;;
esac

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
exec "$PY" "$HERE/launch.py" "$@"
