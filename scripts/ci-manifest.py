#!/usr/bin/env python3
"""CI (release.yml): the update manifest PriSm5 OS reads (docs/prism5-os.md, "Updates").

    scripts/ci-manifest.py --channel dev|stable --version V --build N --commit SHA
        --base-url URL --packages DIR [--previous OLD.json] [--notes FILE] [--notes-url URL]
        --out MANIFEST.json

Gives the packages in DIR their names on the release (PriSm5-<version>-<platform>.<ext>,
renamed in place), and writes the manifest: for each platform the package's name, URL, size,
SHA-256 and the version, build and commit it was made from. Per platform the newest build wins
over --previous (the published manifest): a platform this run did not build (the Mac on a push
to main) keeps its entry, so its players keep the last build made for them, and a run that
finishes after a newer one only adds what is newer. Prints the names of the packages to upload;
exits 3 when nothing is newer than --previous.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys

# (The package scripts' names, any version: scripts/package.ps1, scripts/package-unix.sh.)
PLATFORMS = [
    ("windows-x86_64", re.compile(r"^PriSm5-.+?(-windows-x86_64)?\.zip$"), ".zip"),
    ("linux-x86_64", re.compile(r"^PriSm5-.+-linux-x86_64\.tar\.gz$"), ".tar.gz"),
    ("macos-arm64", re.compile(r"^PriSm5-.+-macos(-arm64)?\.dmg$"), ".dmg"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--channel", required=True, choices=["dev", "stable"])
    p.add_argument("--version", required=True)
    p.add_argument("--build", required=True, type=int)
    p.add_argument("--commit", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--packages", required=True)
    p.add_argument("--previous")
    p.add_argument("--notes")
    p.add_argument("--notes-url", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    previous = {}
    if a.previous and os.path.exists(a.previous):
        with open(a.previous) as f:
            previous = json.load(f)

    built = {}
    for name in sorted(os.listdir(a.packages)):
        for platform, pattern, ext in PLATFORMS:
            if not pattern.match(name):
                continue
            if platform in built:
                sys.exit(f"two packages for {platform}: {built[platform]['name']} and {name}")
            final = f"PriSm5-{a.version}-{platform}{ext}"
            if name != final:
                os.rename(os.path.join(a.packages, name), os.path.join(a.packages, final))
            path = os.path.join(a.packages, final)
            built[platform] = {
                "name": final,
                "url": f"{a.base_url.rstrip('/')}/{final}",
                "size": os.path.getsize(path),
                "sha256": sha256(path),
                "version": a.version,
                "build": a.build,
                "commit": a.commit,
            }
    if not built:
        sys.exit(f"no packages in {a.packages}")
    # Per platform the newest build wins: a run that finishes after a newer one (the nightly
    # Mac build) still brings what it alone built, and never replaces a newer package.
    packages = dict(previous.get("packages", {}))
    newer = []
    for platform, entry in built.items():
        if platform not in packages or packages[platform].get("build", 0) < a.build:
            packages[platform] = entry
            newer.append(platform)
        else:
            print(f"{platform}: the manifest has build {packages[platform].get('build')}, newer than {a.build}", file=sys.stderr)
    for platform in packages:
        if platform not in built:
            print(f"{platform}: not built this time, keeping build {packages[platform].get('build')}", file=sys.stderr)
    if not newer:
        print("nothing newer than the published manifest: not replacing it", file=sys.stderr)
        sys.exit(3)

    notes = ""
    if a.notes and os.path.exists(a.notes):
        with open(a.notes) as f:
            notes = f.read().strip()
    if previous.get("build", 0) > a.build:
        # (Only an older platform's package changed: the rest of the manifest stays the newer build's.)
        manifest = dict(previous)
    else:
        manifest = {
            "schema": 1,
            "channel": a.channel,
            "version": a.version,
            "build": a.build,
            "commit": a.commit,
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "notes": notes,
            "notes_url": a.notes_url,
        }
    manifest["packages"] = packages
    with open(a.out, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    for platform in newer:
        print(packages[platform]["name"])


if __name__ == "__main__":
    main()
