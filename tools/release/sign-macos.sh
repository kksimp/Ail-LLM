#!/usr/bin/env bash
# Signs and notarizes the Mac download, on the Mac, after engines.sh made the program (on any machine):
#   tools/release/sign-macos.sh build/engines/aarch64-macos/ail-llm
# signs a copy of the program, makes the app around it (app.sh) and has Apple check the whole.
# It needs in the environment:
#   SIGN_IDENTITY   "Developer ID Application: NAME (TEAM)", from `security find-identity -v -p codesigning`
#   NOTARY_PROFILE  a keychain profile of `xcrun notarytool store-credentials`, or
#   NOTARY_KEY, NOTARY_KEY_ID, NOTARY_ISSUER   the path of an App Store Connect API key, its id and its issuer
# Only Apple's tools read the key; nothing here prints it.
set -euo pipefail
cd "$(dirname "$0")/../.."
engine="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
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

exe="$tmp/ail-llm"
cp "$engine" "$exe"
codesign --force --sign "$SIGN_IDENTITY" --options runtime --timestamp --identifier us.voltare.ail-llm "$exe"
codesign --verify --strict "$exe"
"$exe" --version

tools/release/app.sh "$exe" --sign "$SIGN_IDENTITY"
app="build/release/ail-llm.app"
zip="$(ls build/release/ail-llm-*-macos-arm64.zip)"
notarize "$zip"
xcrun stapler staple "$app"
xcrun stapler validate "$app"
rm "$zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "$zip"
spctl --assess --type execute --verbose=2 "$app"
shasum -a 256 "$zip"
