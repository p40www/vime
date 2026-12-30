"""Version policy for p40www/vime Pages. Only the controller on docs-preview runs in publish."""

import html
import json
import os
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

REPO = "p40www/vime"
ORIGIN = f"https://github.com/{REPO}.git"
HOME = "https://p40www.github.io/vime/"
BRANCH = "docs-preview-state"
BASELINE = "ebbc58259be9c73c842fd842208c44788b1c56aa"
LIMIT = 5
PUBLISH = {"deploy", "preview", "restore"}


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_sha(sha):
    require(re.fullmatch("[0-9a-f]{40}", sha), "Expected a full commit SHA")
    return sha


def initial_state():
    return {
        "current": BASELINE,
        "versions": [{"sha": BASELINE, "pinned": True, "label": "Original Vime · 初始版本"}],
    }


def resolve(operation, value, head, state):
    value = value.strip().lower()
    if operation == "cleanup":
        return state["current"]
    if operation == "restore" or (operation in PUBLISH and value in ("", "latest")):
        return check_sha(head)
    require(re.fullmatch("[0-9a-f]{7,40}", value), "Enter a commit SHA (7 to 40 hex digits).")
    matches = [v["sha"] for v in state["versions"] if v["sha"].startswith(value)]
    require(len(matches) <= 1, "Ambiguous short SHA. Use more digits.")
    if matches:
        return matches[0]
    require(operation not in {"unpin", "delete"}, "No matching published version.")
    actual = run("gh", "api", f"repos/{REPO}/commits/{value}", "--jq", ".sha")
    require(actual.startswith(value), "GitHub returned a different SHA.")
    return check_sha(actual)


def change(state, operation, sha, protect=False, label="", rebuild=False):
    """Return an updated manifest. Versions are ordered by last publication."""
    check_sha(sha)
    require(operation in PUBLISH | {"pin", "unpin", "delete", "cleanup"}, "Unknown operation.")
    require(not rebuild or operation in PUBLISH, "Only deploy, preview or restore can rebuild.")
    require(not protect or operation in PUBLISH | {"pin"}, "Protection conflicts with this operation.")
    label = label.strip()
    require(not label or protect or operation == "pin", "Select protect or pin to set a label.")
    require(
        len(label) <= 72 and (not label or label.isprintable()), "Use a single-line label of up to 72 characters."
    )
    result = deepcopy(state)
    versions = result["versions"]
    item = next((v for v in versions if v["sha"] == sha), None)
    if operation == "delete":
        require(item, "Version not found.")
        require(sha != result["current"], "Deploy a different homepage before deleting the current one.")
        require(not item["pinned"], "Protected version. Run unpin first.")
        versions.remove(item)
    elif operation == "unpin":
        require(item, "Version not found.")
        item.update(pinned=False, label="")
    elif operation == "cleanup":
        versions[:] = [v for v in versions if v["pinned"] or v["sha"] == result["current"]]
    else:
        if not item:
            item = {"sha": sha, "pinned": False, "label": ""}
            versions.insert(0, item)
        if operation in PUBLISH:
            versions.remove(item)
            versions.insert(0, item)
        if operation in {"deploy", "restore"}:
            result["current"] = sha
        if protect or operation == "pin":
            item["pinned"] = True
            if label:
                item["label"] = label
        # Pinned versions and the current homepage never consume the ordinary history quota.
        history = [v for v in versions if not v["pinned"] and v["sha"] != result["current"]]
        for expired in history[LIMIT:]:
            versions.remove(expired)
    prefixes = {check_sha(v["sha"])[:12] for v in versions}
    require(len(prefixes) == len(versions), "Duplicate version or 12-digit URL collision.")
    require(any(v["sha"] == result["current"] for v in versions), "Missing current snapshot.")
    return result


def requested(state, sha):
    return change(
        state,
        os.environ["OPERATION"],
        sha,
        os.getenv("PROTECT", "").lower() == "true",
        os.getenv("LABEL", ""),
        os.getenv("REBUILD", "").lower() == "true",
    )


def plan():
    previous = run("git", "ls-remote", "--heads", ORIGIN, f"refs/heads/{BRANCH}")
    if previous:
        previous = check_sha(previous.split()[0])
        source = run(
            "gh",
            "api",
            f"repos/{REPO}/contents/versions.json?ref={previous}",
            "-H",
            "Accept: application/vnd.github.raw+json",
        )
        state = json.loads(source)
        saved = {v["sha"] for v in state["versions"]}
    else:
        previous, state, saved = "new", initial_state(), set()
    sha = resolve(os.environ["OPERATION"], os.environ["TARGET"], run("git", "rev-parse", "HEAD"), state)
    updated = requested(state, sha)
    if os.getenv("REBUILD", "").lower() == "true":
        saved.discard(sha)
    builds = [v["sha"] for v in updated["versions"] if v["sha"] not in saved]
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"target={sha}\nprevious={previous}\nbuilds={' '.join(builds)}", file=out)
    print(f"Requested {sha}. Building {len(builds)} snapshot(s).")


def render(state):
    rows = []
    for item in state["versions"]:
        sha = item["sha"]
        key = sha[:12]
        badges = ""
        if sha == state["current"]:
            badges += '<span class="live">当前展示</span>'
        if item["pinned"]:
            badges += '<span class="pin">已保护</span>'
        name = html.escape(item["label"])
        rows.append(f"""<article>
<div><a class="hash" href="https://github.com/{REPO}/commit/{sha}" title="{sha}">{key}</a>
{badges}<strong>{name}</strong><small>{html.escape(item["built"])} UTC</small></div>
<nav><a href="../{key}/">English ↗</a><a href="../zh/{key}/" lang="zh">中文 ↗</a></nav>
</article>""")
    template = Path(__file__).with_name("catalog.html").read_text(encoding="utf-8")
    return template.replace("<!-- versions -->", "\n".join(rows))


def assemble():
    previous, sha = os.environ["PREVIOUS"], check_sha(os.environ["RESOLVED"])
    archive, site = Path("archive"), Path("site")
    if previous == "new":
        run("git", "init", "-b", BRANCH, str(archive))
        run("git", "-C", str(archive), "remote", "add", "origin", ORIGIN)
        old = initial_state()
    else:
        run("git", "clone", "--depth=1", "--single-branch", "--branch", BRANCH, ORIGIN, str(archive))
        require(
            run("git", "-C", str(archive), "rev-parse", "HEAD") == check_sha(previous),
            "State changed during build. Run the workflow again.",
        )
        old = json.loads((archive / "versions.json").read_text(encoding="utf-8"))
    state = requested(old, sha)
    snapshots = archive / "snapshots"
    snapshots.mkdir(exist_ok=True)
    wanted = {v["sha"] for v in state["versions"]}
    for path in snapshots.iterdir():
        if check_sha(path.name) not in wanted:
            shutil.rmtree(path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    for item in state["versions"]:
        commit = item["sha"]
        src, dst = Path("staged") / commit, snapshots / commit
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            item["built"] = now
        for lang in ("en", "zh"):
            require((dst / lang / "index.html").stat().st_size > 0, f"Missing {lang} homepage for {commit}")
        require(not any(p.is_symlink() for p in dst.rglob("*")), "Snapshots must not contain symlinks.")

    current = snapshots / state["current"]
    shutil.copytree(current / "en", site)
    shutil.copytree(current / "zh", site / "zh")
    for commit in sorted(wanted):
        # lang-toggle.js inserts zh immediately after /vime/, also on versioned pages.
        shutil.copytree(snapshots / commit / "en", site / commit[:12])
        shutil.copytree(snapshots / commit / "zh", site / "zh" / commit[:12])
    catalog = site / "versions"
    catalog.mkdir()
    (catalog / "index.html").write_text(render(state), encoding="utf-8")
    manifest = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    (archive / "versions.json").write_text(manifest, encoding="utf-8")
    (catalog / "versions.json").write_text(manifest, encoding="utf-8")
    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    require(size < 1_000_000_000, "Site exceeds the 1 GB Pages limit. Unpin or clean up older versions.")
    report = [
        f"## Vime · {os.environ['OPERATION']}",
        f"[Homepage]({HOME}) · `{state['current']}`",
        f"[Version catalog]({HOME}versions/) · {len(wanted)} snapshots · {size / 1e6:.1f} MB",
    ]
    if sha in wanted:
        report.append(f"Target `{sha}` · [English]({HOME}{sha[:12]}/) · [中文]({HOME}zh/{sha[:12]}/)")
    removed = sorted(v["sha"][:12] for v in old["versions"] if v["sha"] not in wanted)
    if removed:
        report.append("Removed from Pages: " + ", ".join(removed))
    Path("report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"plan": plan, "assemble": assemble}[sys.argv[1]]()
