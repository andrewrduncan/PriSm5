#!/usr/bin/env bash
# CI (release.yml, publish-dev): the packages in ./packages to the developer channel, the
# prerelease "dev" (docs/prism5-os.md, "Updates"). SHA, VERSION, BUILD and GH_TOKEN from the
# job. The packages first, dev.json last; then the packages no manifest needs any more go.
set -euo pipefail
repo="$GITHUB_REPOSITORY"
rel=dev
keep_builds=1
url="https://github.com/$repo/releases/download/$rel"

if ! gh release view "$rel" --repo "$repo" >/dev/null 2>&1; then
  gh api "repos/$repo/git/refs" -f ref="refs/tags/$rel" -f sha="$SHA" >/dev/null 2>&1 || true
  gh release create "$rel" --repo "$repo" --prerelease --latest=false --verify-tag \
    --title "PriSm5 developer build" --notes "The developer channel: filled in by the release workflow."
fi
rm -f previous.json
# Missing is valid only for the first publication. A failed read of an existing manifest
# must not turn a late publisher into a fresh channel and discard newer platforms.
gh release view "$rel" --repo "$repo" --json assets > assets-before.json
has_manifest="$(python3 -c 'import json; print(any(a["name"] == "dev.json" for a in json.load(open("assets-before.json"))["assets"]))')"
if [ "$has_manifest" = True ]; then
  gh release download "$rel" --repo "$repo" -p dev.json -O previous.json
fi

# What changed since the build the channel has (its commit, when this repository has it).
prev_commit="$( [ -f previous.json ] && python3 -c 'import json,sys; print(json.load(open("previous.json")).get("commit",""))' || true)"
if [ -n "$prev_commit" ] && git cat-file -e "$prev_commit^{commit}" 2>/dev/null && git merge-base --is-ancestor "$prev_commit" "$SHA"; then
  git log --no-merges --format='- %s' "$prev_commit..$SHA" | head -80 > notes.txt
else
  git log --no-merges --format='- %s' -20 "$SHA" > notes.txt
fi

set +e
python3 scripts/ci-manifest.py --channel dev --version "$VERSION" --build "$BUILD" --commit "$SHA" \
  --base-url "$url" --packages packages --previous previous.json --notes notes.txt \
  --notes-url "https://github.com/$repo/releases/tag/$rel" --out dev.json > upload.txt
status=$?
set -e
if [ $status = 3 ]; then echo "A newer build is already published: nothing to do." | tee -a "$GITHUB_STEP_SUMMARY"; exit 0; fi
[ $status = 0 ] || exit $status

while read -r name; do
  echo "uploading $name"
  gh release upload "$rel" "packages/$name" --repo "$repo" --clobber
done < upload.txt
gh release upload "$rel" dev.json --repo "$repo" --clobber

# The tag and the release's text follow the newest build the manifest names.
top_build="$(python3 -c 'import json; print(json.load(open("dev.json"))["build"])')"
if [ "$top_build" = "$BUILD" ]; then
  # (The run's token may not move a ref onto a commit that changed a workflow file: then the
  # tag stays, with a warning; the manifest and the text below name the build's commit.)
  if ! gh api -X PATCH "repos/$repo/git/refs/tags/$rel" -f sha="$SHA" -F force=true >/dev/null; then
    echo "::warning::the tag $rel was not moved to ${SHA:0:8} (a workflow file changed since it was set?)"
  fi
  {
    echo "Developer build **$VERSION** from \`${SHA:0:8}\` ($(date -u '+%Y-%m-%d %H:%M UTC'))."
    echo
    echo "PriSm5 OS installs these itself (Settings > Updates, channel Developer). Changes since the"
    echo "previous build:"
    echo
    cat notes.txt
  } > body.md
  gh release edit "$rel" --repo "$repo" --notes-file body.md --title "PriSm5 developer build $VERSION" --prerelease --latest=false
fi

# Prune: keep dev.json and whatever it names (the newest build per system); older packages go.
python3 - "$keep_builds" <<'PY' > prune.txt
import json, re, subprocess, sys, os
keep = int(sys.argv[1])
m = json.load(open("dev.json"))
named = {p["name"] for p in m["packages"].values()}
assets = json.loads(subprocess.check_output(["gh", "release", "view", "dev", "--repo", os.environ["GITHUB_REPOSITORY"], "--json", "assets"]))["assets"]
builds = {}
for a in assets:
    g = re.match(r"^PriSm5-.+-dev\.(\d+)-", a["name"])
    if g:
        builds.setdefault(int(g.group(1)), []).append(a["name"])
newest = sorted(builds)[-keep:]
for b, names in builds.items():
    if b in newest:
        continue
    for n in names:
        if n not in named:
            print(n)
PY
while read -r name; do
  echo "removing $name"
  gh release delete-asset "$rel" "$name" --repo "$repo" --yes
done < prune.txt
echo "Published $VERSION to the developer channel: $(tr '\n' ' ' < upload.txt)" >> "$GITHUB_STEP_SUMMARY"
