"""tools/lumi/nodi.sh: the node-hours of each of the last 7 days, the average
a day, what is left and the days to the plan's end, from sacct and
lumi-allocations (stand-ins here, as squeue)."""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import budget

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "lumi" / "nodi.sh"

pytestmark = pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None,
                                reason="needs POSIX bash")


def test_a_job_is_billed_on_the_days_it_ran():
    now = dt.datetime(2026, 10, 25, 9, 0)
    jobs = budget.parse_sacct(
        "1|eullm-campaign|standard-g|COMPLETED|14400|1|cpu=56,gres/gpu=8,mem=480G,node=1|"
        "2026-10-23T22:00:00|2026-10-24T02:00:00\n"
        "2|eullm-campaign|small-g|RUNNING|3600|1|cpu=28,gres/gpu=4,mem=200G,node=1|"
        "2026-10-25T08:00:00|Unknown\n")
    days = budget.per_day(jobs, dt.date(2026, 10, 23), now)
    # A node is 4 GPU-hours an hour; four GCDs of small-g 0.5 each.
    assert days == {dt.date(2026, 10, 23): 8.0, dt.date(2026, 10, 24): 8.0,
                    dt.date(2026, 10, 25): 2.0}


def test_nodi_prints_the_week_what_is_left_and_the_days_to_the_plans_end(tmp_path):
    now = dt.datetime.now().replace(microsecond=0)
    day = dt.datetime.combine(now.date() - dt.timedelta(days=3), dt.time())
    rows = [f"1|eullm-campaign|standard-g|COMPLETED|86400|1|cpu=56,gres/gpu=8,mem=480G,node=1|"
            f"{day.isoformat()}|{(day + dt.timedelta(days=1)).isoformat()}",
            f"2|eullm-campaign|small-g|RUNNING|3600|1|cpu=28,gres/gpu=4,mem=200G,node=1|"
            f"{(now - dt.timedelta(hours=1)).isoformat()}|Unknown"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sacct").write_text("#!/bin/bash\ncat <<'EOF'\n" + "\n".join(rows) + "\nEOF\n",
        encoding="utf-8")
    (bin_dir / "lumi-allocations").write_text(
        "#!/bin/bash\ncat <<'EOF'\nData updated: 2026-10-25 06:00:00\n"
        "  project_465003366     |  0/1000 (0.0%) core/hours|  4135/18000 (23.0%) gpu/hours|\n"
        "EOF\n", encoding="utf-8")
    (bin_dir / "squeue").write_text(
        "#!/bin/bash\ncase \"$*\" in *RUNNING*) echo eullm-campaign/small-g ;; "
        "*) echo eullm-campaign/standard-g; echo eullm-campaign/standard-g ;; esac\n",
            encoding="utf-8")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", USER="tester",
               PY=sys.executable, CAMPAIGN_DIR=str(tmp_path / "campaign"))
    env.pop("EULLM_REPO", None)
    p = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    out = p.stdout
    assert f"{day.date()}  {day.strftime('%a %d-%m'):<14}   24.0  {'#' * 24}" in out
    assert "last 7 days, to now" in out and "24.5  (3.5 a day)" in out
    assert "3,466 node-hours billed by lumi-allocations (updated 2026-10-25 06:00:00)" in out
    assert "to the plan's end 2027-03-09" in out and "to the allocation's end 2027-03-12" in out
    assert "the hours run out on" not in out and "they last past 2027-03-09" in out
    assert "days with the machine up" in out
    assert "straight line" not in out and "around the clock" not in out
    assert "Running: eullm-campaign/small-g x1" in out
    assert "Waiting: eullm-campaign/standard-g x2" in out


def test_an_announced_downtime_is_left_out_of_the_days_to_go():
    """CSC's notice of 27-11-2026: LUMI offline 11-29 January 2027."""
    now = dt.datetime(2026, 11, 26, 21, 40)
    down = budget.parse_downtime("2027-01-11:2027-01-29")
    assert down == [(dt.date(2027, 1, 11), dt.date(2027, 1, 29))]
    # 19 days of it fall between now and the end: no job runs in them.
    up = budget.up_seconds(now, dt.datetime(2027, 3, 10), down) / 86400
    assert 84.0 < up < 84.2


def test_the_hours_run_out_later_across_a_downtime():
    now = dt.datetime(2026, 12, 20)
    down = budget.parse_downtime("2027-01-11:2027-01-29")
    # 30 days' worth: 22 before the downtime, the other 8 after it.
    out = budget.runs_out(300, 10, now, dt.date(2027, 3, 9), down)
    assert out["date"] == "2027-02-07"
    # Spent before it starts: unchanged.
    assert budget.runs_out(100, 10, now, dt.date(2027, 3, 9), down)["date"] == "2026-12-30"
    assert budget.parse_downtime("") == [] and budget.parse_downtime(" 2027-01-11 ") == [
        (dt.date(2027, 1, 11), dt.date(2027, 1, 11))]
