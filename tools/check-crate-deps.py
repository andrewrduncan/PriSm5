#!/usr/bin/env python3
"""The crate dependency rules of ARCH-SPEC.md §2 and §9 A4, over the workspace's path
dependencies (direct and through other workspace crates). Exit 1 with the broken rules."""
import json, subprocess, sys

meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"], check=True, capture_output=True, text=True).stdout)
ws = {p["name"]: p for p in meta["packages"]}
direct = {n: {d["name"] for d in p["dependencies"] if d.get("path") and d["kind"] in (None, "build")} for n, p in ws.items()}

def reach(n, seen=None):
    seen = set() if seen is None else seen
    for d in direct.get(n, ()):
        if d not in seen:
            seen.add(d)
            reach(d, seen)
    return seen

BACKENDS = {"backend-vulkan", "backend-amd", "backend-metal"}
broken = []
def rule(ok, text):
    if not ok:
        broken.append(text)

for shared in ("guest-gpu", "gpu-backend", "platform", "prism-util", "gpu-hal"):
    if shared in ws:
        rule(not (reach(shared) & BACKENDS), f"{shared} depends on a backend: {sorted(reach(shared) & BACKENDS)}")
# The shared crates may not expose driver vocabulary through an external crate,
# either directly or through another workspace dependency. Cargo metadata uses
# the package name even for a renamed dependency.
def vulkan_dependencies(n):
    forbidden = {"ash", "vulkano", "vulkanalia", "erupt", "vk-sys"}
    return {d["name"] for d in ws[n]["dependencies"]
            if d["kind"] in (None, "build") and
            (d["name"] in forbidden or
             (d["name"] == "sdl3" and "ash" in d["features"]))}

for shared in ("guest-gpu", "gpu-backend", "platform", "prism-util"):
    if shared in ws:
        for n in sorted({shared} | (reach(shared) & set(ws))):
            types = vulkan_dependencies(n)
            rule(not types, f"{shared} reaches Vulkan dependencies via {n}: {sorted(types)}")

if "platform" in ws:
    rule(not (reach("platform") & {"guest-gpu", "gpu-backend"}), "platform depends on GPU vocabulary")
rule(not any("prism5" in reach(n) for n in ws if n != "prism5"), "a workspace crate depends on prism5")
if "gpu-backend" in ws:
    rule(direct["gpu-backend"] <= {"guest-gpu", "prism-util"}, f"gpu-backend depends directly beyond guest-gpu: {sorted(direct['gpu-backend'] - {'guest-gpu', 'prism-util'})}")
for n in ("guest-gpu", "gpu-backend", "platform"):
    if n in ws:
        rule("gpu-hal" not in reach(n), f"{n} depends on gpu-hal (hal is not shared vocabulary, A4)")
if "prism-util" in ws:
    rule(not (reach("prism-util") & set(ws)), f"prism-util depends on workspace crates: {sorted(reach('prism-util') & set(ws))}")
if "backend-vulkan" in ws:
    rule(not (reach("backend-vulkan") & {"backend-amd", "backend-metal"}), "backend-vulkan depends on another backend")
if "backend-amd" in ws:
    # Native code must use the guest/backend vocabulary. Vulkan may be used
    # for present and fallback, and brings its private HAL transitively.
    rule("gpu-hal" not in direct["backend-amd"], "backend-amd depends directly on gpu-hal")
    rule("backend-metal" not in reach("backend-amd"), "backend-amd depends on backend-metal")
rule("backend-metal" not in {d for n in ws if n != "prism5" for d in reach(n)}, "a workspace crate other than prism5 depends on backend-metal")

if broken:
    print("crate dependency rules broken:\n  " + "\n  ".join(broken))
    sys.exit(1)
print(f"crate dependency rules hold ({len(ws)} crates)")
