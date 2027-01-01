#!/usr/bin/env python3
"""Adds to the installer `ail package` made what it has no option for: the `ail-llm` command in a terminal, and taking
out the menu entry of AIL Chat, the app's name in 0.1.0. app.sh runs it on Linux; app.ps1 has its twin.
    installer.py DIR    the unpacked package (install.sh in it)
It stops when the installer is not the one it knows."""
import os, sys

def put(text, before, new):
    if text.count(before) != 1:
        sys.exit(f"installer: install.sh has changed: {before!r} is there {text.count(before)} times")
    return text.replace(before, new + before)

top = sys.argv[1]
path = os.path.join(top, "install.sh")
text = open(path).read()
text = put(text, 'if [ "${1:-}" = --remove ]; then\n', r'''bin="$HOME/.local/bin"
command="$bin/ail-llm"
ours() { [ -L "$command" ] && [ "$(readlink "$command")" = "$dest/ail-llm" ]; }
''')
text = put(text, '''    printf '%s is removed\\n' "$name"\n''', '''    if ours; then rm -f "$command"; fi\n''')
text = put(text, '''printf '%s is in the application menu;''', r'''rm -f "$data/applications/ail-chat.desktop"
mkdir -p "$bin"
if [ ! -e "$command" ] && [ ! -L "$command" ] || ours; then
    ln -sfn "$dest/ail-llm" "$command"
    printf 'The command is %s\n' "$command"
    case ":$PATH:" in *":$bin:"*) ;; *) printf '%s is not on your PATH yet; a new login often adds it\n' "$bin" ;; esac
else
    printf '%s is another program, left as it is\n' "$command"
fi
''')
open(path, "w").write(text)
link = os.path.join(top, "ail-llm")
if not os.path.lexists(link):
    os.symlink("files/engine/ail-llm", link)
