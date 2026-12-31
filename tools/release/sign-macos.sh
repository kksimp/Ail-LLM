#!/usr/bin/env bash
# Signs and notarizes the Mac downloads, on the Mac, after package.sh made the program's archive (on any machine):
#   tools/release/sign-macos.sh ail-llm-VERSION-macos-arm64.tar.gz
# writes the archive again with the signed program, makes the app around that program (app.sh) and has Apple check both.
# It needs in the environment:
#   SIGN_IDENTITY   "Developer ID Application: NAME (TEAM)", from `security find-identity -v -p codesigning`
#   NOTARY_PROFILE  a keychain profile of `xcrun notarytool store-credentials`, or
#   NOTARY_KEY, NOTARY_KEY_ID, NOTARY_ISSUER   the path of an App Store Connect API key, its id and its issuer
# Only Apple's tools read the key; nothing here prints it. A program alone can't carry Apple's ticket, so a Mac asks Apple
# the first time it runs; the app carries its own.
set -euo pipefail
cd "$(dirname "$0")/../.."
archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
: "${SIGN_IDENTITY:?}"
if [ -n "${NOTARY_PROFILE:-}" ]; then
    login=(--keychain-profile "$NOTARY_PROFILE")
else
    login=(--key "${NOTARY_KEY:?}" --key-id "${NOTARY_KEY_ID:?}" --issuer "${NOTARY_ISSUER:?}")
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
notarize() {
    # A refused program is still status 0.
    xcrun notarytool submit "$1" "${login[@]}" --wait --timeout 30m | tee "$tmp/answer"
    grep -q 'status: Accepted' "$tmp/answer" || { echo "sign-macos: Apple did not accept $1; 'xcrun notarytool log ID' says why" >&2; exit 1; }
}

mkdir "$tmp/cli"
tar -xzf "$archive" -C "$tmp/cli"
dir="$(ls "$tmp/cli")"
exe="$tmp/cli/$dir/ail-llm"
codesign --force --sign "$SIGN_IDENTITY" --options runtime --timestamp --identifier us.voltare.ail-llm "$exe"
codesign --verify --strict "$exe"
"$exe" --version
ditto -c -k "$exe" "$tmp/ail-llm.zip"
notarize "$tmp/ail-llm.zip"

tools/release/app.sh "$exe" --sign "$SIGN_IDENTITY"
app="build/release/AIL Chat.app"
zip="$(ls build/release/ail-chat-*-macos-arm64.zip)"
notarize "$zip"
xcrun stapler staple "$app"
xcrun stapler validate "$app"
rm "$zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "$zip"
spctl --assess --type execute --verbose=2 "$app"

COPYFILE_DISABLE=1 tar -C "$tmp/cli" -czf "$archive" "$dir"
shasum -a 256 "$archive" "$zip"
