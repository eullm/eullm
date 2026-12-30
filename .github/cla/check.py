"""Read only GitHub metadata. Run from the trusted base of the pull request."""

import json
import re
import subprocess
import sys
from pathlib import Path

OWNER = 58369875  # primoco
LINE = "I have read and agree to the Contributor Licence Agreement in CLA.md."
QUERY = """
query($repo:String!, $number:Int!, $cursor:String) {
 repository(owner:"eullm", name:$repo) {
  pullRequest(number:$number) {
   headRefOid baseRefOid body author { login ... on User { databaseId } }
   editor { login ... on User { databaseId } }
   commits(first:50, after:$cursor) {
    totalCount pageInfo {endCursor hasNextPage}
    nodes { commit { oid authors(first:50) {
     totalCount nodes { user { login databaseId } }
    } } }
   }
  }
 }
}
"""


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def declared(body):
    return any(line == LINE for line in (body or "").splitlines())


def identity(user):
    if not user or not user.get("databaseId"):
        raise ValueError("Unlinked author or bot. Maintainer review required.")
    return user["databaseId"]


def participants(pr, commits):
    users = {identity(pr["author"]): pr["author"]["login"]}
    if not commits or len(commits) != pr["commits"]["totalCount"]:
        raise ValueError("Incomplete commit list")
    for commit in commits:
        group = commit["authors"]
        if not group["nodes"] or len(group["nodes"]) != group["totalCount"]:
            raise ValueError("Incomplete commit author list")
        for entry in group["nodes"]:
            user = entry["user"]
            uid = identity(user)
            users[uid] = user["login"]
    return users


def covered(uid, pr, records, blob):
    if uid == OWNER:
        return True
    if any(r["user_id"] == uid and r["cla_blob"] == blob for r in records):
        return True
    return (identity(pr["author"]) == uid and declared(pr["body"])
            and (not pr["editor"] or pr["editor"].get("databaseId") == uid))


def prior(repo, uid, login, blob):
    # A merged declaration is reusable only in this repository at the same CLA.
    if not re.fullmatch(r"[a-zA-Z0-9-]+", login):
        return False
    q = f'repo:{repo} is:pr is:merged author:{login} in:body "Contributor Licence Agreement"'
    hits = api("search/issues", "-X", "GET", "-f", f"q={q}", "-f", "per_page=100")
    for hit in hits["items"]:
        if hit["user"]["id"] != uid or not declared(hit["body"]):
            continue
        n = hit["number"]
        old = api("graphql", "-f", f"query={QUERY}", "-f", "repo=" + repo.split("/")[1],
                  "-F", f"number={n}")["data"]["repository"]["pullRequest"]
        if identity(old["author"]) != uid or not covered(uid, old, [], blob):
            continue
        if api(f"repos/{repo}/contents/CLA.md?ref={old['baseRefOid']}")["sha"] == blob:
            print(f"Prior declaration for {login} in PR #{n}")
            return True
    return False


def check(repo, number, head, base):
    records = json.loads(Path(__file__).with_name("records.json").read_text(encoding="utf-8"))
    blob = api(f"repos/{repo}/contents/CLA.md?ref={base}")["sha"]
    commits = {}
    args = ["graphql", "-f", f"query={QUERY}", "-f", "repo=" + repo.split("/")[1],
            "-F", f"number={number}"]
    cursor = []
    while True:
        pr = api(*args, *cursor)["data"]["repository"]["pullRequest"]
        if (pr["headRefOid"], pr["baseRefOid"]) != (head, base):
            raise ValueError("PR changed during verification. Run the latest check.")
        page = pr["commits"]
        for node in page["nodes"]:
            commits[node["commit"]["oid"]] = node["commit"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = ["-f", "cursor=" + page["pageInfo"]["endCursor"]]
    missing = []
    for uid, login in participants(pr, commits.values()).items():
        if not covered(uid, pr, records, blob) and not prior(repo, uid, login, blob):
            missing.append(login)
        else:
            print(f"Covered: {login} ({uid})")
    if missing:
        print("CLA missing for", ", ".join(missing))
        print("PR authors can add this exact line to their description:", LINE)
        print("Other authors need their own evidence. See CONTRIBUTING.md.")
        sys.exit(1)


if __name__ == "__main__":
    check(*sys.argv[1:])
