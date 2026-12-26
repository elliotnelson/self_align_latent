"""scripts/jobs/self_remove.sh: a pod removes itself only when nothing on it can be lost. Everything it talks to is a stand-in: runpodctl, ps,
nvidia-smi and artifacts.py. The last test runs the whole of then_push.sh and needs GNU find and bash 4, so it skips on a Mac."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUBS = {
    # what `runpodctl` was asked is appended to calls; RUNPODCTL=old|new|broken says which form of the command works
    "runpodctl": '''echo "$*" >> "$W/calls"; echo "using key $RUNPOD_API_KEY"
case "$RUNPODCTL $1 $2" in "old remove pod"|"old get pod"|"new pod delete"|"new pod get") exit 0;; esac; exit 1''',
    "nvidia-smi": '[ -n "$GPU" ] || exit 9; printf "%b" "$GPU"',
    "sleep": 'echo "sleep $1" >> "$W/calls"; [ -n "$KEEP_DURING_WAIT" ] && touch "$W/KEEP_POD"; exit 0',
    # the script itself, the wrapper above it, RunPod's own processes, then whatever a test adds
    "ps": '''p=$PPID   # up through the script's subshells to the script itself, whose parent is the wrapper
while up=$(/bin/ps -o ppid= -p $p | tr -d " "); /bin/ps -o args= -p "$up" | grep -q self_remove.sh; do echo "$p $up bash scripts/jobs/self_remove.sh 0"; p=$up; done
echo "$p 71 bash scripts/jobs/self_remove.sh 0"
echo "71 70 bash scripts/jobs/then_push.sh bash scripts/jobs/e68.sh"; echo "70 1 bash -c setsid nohup bash scripts/jobs/then_push.sh"
echo "1 0 bash /start.sh"; echo "60 1 /usr/local/bin/python /usr/local/bin/jupyter-lab --allow-root"; echo "61 1 sshd: /usr/sbin/sshd"
n=$(cat "$W/ps_calls" 2>/dev/null || echo 0); echo $((n + 1)) > "$W/ps_calls"
[ "$n" -lt "${OTHER_FOR:-99}" ] && [ -n "$OTHER" ] && echo "$OTHER"; exit 0''',
}
# artifacts.py: FAIL names the command that finds something missing
ARTIFACTS = '''import os, sys
w, a = os.environ["W"], sys.argv[1:]
open(w + "/calls", "a").write("artifacts " + " ".join(a) + "\\n")
name = a[0] + ("-check" if "--check" in a else "")
sys.exit(name in os.environ.get("FAIL", "").split(","))
'''


@pytest.fixture
def pod(tmp_path):
    """A stand-in pod. pod(**env) runs self_remove.sh after a job and returns (what was asked of the stand-ins, POD_KEPT or None, output)."""
    repo, bin_ = tmp_path / "self_align_latent", tmp_path / "bin"
    for d in ("scripts/jobs", "data", "runs/e1_t_a-1/align/lora", "runs/e1_t_a-1/rx4/lora", "runs/_pod_logs/x"):
        (repo / d).mkdir(parents=True)
    bin_.mkdir()
    for n, body in STUBS.items():
        (bin_ / n).write_text("#!/usr/bin/env bash\n" + body + "\n")
        (bin_ / n).chmod(0o755)
    (repo / "scripts/artifacts.py").write_text(ARTIFACTS)
    for f in ("self_remove.sh", "then_push.sh"):
        (repo / "scripts/jobs" / f).write_text((ROOT / "scripts/jobs" / f).read_text())
    (tmp_path / "environ").write_bytes(b"PATH=/bin\0RUNPOD_POD_ID=pod123\0RUNPOD_API_KEY=secret-key\0")
    (repo / "data/old.txt").write_text("from the bootstrap")
    old = tmp_path / "mark"
    old.touch()
    os.utime(repo / "data/old.txt", (1, 1))
    for f in (repo / "scripts").rglob("*.*"):
        os.utime(f, (1, 1))

    def run(*argv, rc="0", **env):
        e = {"PATH": f"{bin_}:{os.environ['PATH']}", "W": str(tmp_path), "SAL_WS": str(tmp_path), "SAL_PID1_ENV": str(tmp_path / "environ"),
             "SAL_PY": sys.executable, "RUNPODCTL": "old", "GPU": "0\\n4\\n", "HOME": str(tmp_path), **env}
        argv = argv or ("scripts/jobs/self_remove.sh", rc, str(old), "runs/_pod_logs/x", "runs/e1_t_a-1", "runs/_pod_logs/x")
        p = subprocess.run(["bash", *argv], cwd=repo, env=e, capture_output=True, text=True, timeout=60)
        calls, kept = tmp_path / "calls", tmp_path / "POD_KEPT"
        return calls.read_text().splitlines() if calls.exists() else [], kept.read_text() if kept.exists() else None, p.stdout + p.stderr

    run.dir, run.repo = tmp_path, repo
    return run


def removed(calls):
    return any(c in ("remove pod pod123", "pod delete pod123") for c in calls)


def test_a_clean_job_removes_its_own_pod_after_every_check(pod):
    calls, _, out = pod()
    assert calls == ["artifacts verify runs/e1_t_a-1/align", "artifacts results --check runs/e1_t_a-1 runs/_pod_logs/x", "sleep 300",
                     "artifacts results runs/_pod_logs/x", "remove pod pod123", "sleep 30"], out
    assert "pod123" in (pod.repo / "runs/_pod_logs/x/removed.txt").read_text()
    assert "secret-key" not in out and "[key]" in out


@pytest.mark.parametrize("env, why", [
    ({"rc": "3"}, "the job exited 3"),
    ({"FAIL": "verify"}, "an adapter is not on HF"),
    ({"FAIL": "results-check"}, "a result file is not on HF"),
    ({"FAIL": "results"}, "closing note"),
    ({"GPU": "0\\n38000\\n"}, "38000 MiB"),
    ({"GPU": ""}, "nvidia-smi failed"),
    ({"GPU": "[N/A]\\n"}, "unreadable"),
    ({"OTHER": "90 1 bash /workspace/launch_e68c.sh"}, "launch_e68c.sh"),   # a job that waits for PUSH_DONE uses no GPU yet
    ({"OTHER": "90 1 python3 -u -m sal.cli run configs/smoke.yaml"}, "sal.cli"),
    ({"OTHER": "90 1 bash scripts/jobs/then_push.sh bash scripts/jobs/e54.sh"}, "e54.sh"),
    ({"KEEP_DURING_WAIT": "1"}, "KEEP_POD"),
    ({"SAL_PID1_ENV": "/dev/null"}, "no pod id"),
])
def test_any_doubt_keeps_the_pod_and_says_why(pod, env, why):
    calls, kept, out = pod(**env)
    assert not removed(calls) and kept and why in kept, out


def test_files_outside_runs_and_a_keep_file_keep_the_pod(pod):
    (pod.repo / "data/new.jsonl").write_text("made by the job")
    os.utime(pod.repo / "data/new.jsonl", (4e9, 4e9))
    calls, kept, _ = pod()
    assert not removed(calls) and "data/new.jsonl" in kept
    (pod.repo / "data/new.jsonl").unlink()
    (pod.dir / "KEEP_POD").touch()
    calls, kept, _ = pod()
    assert not removed(calls) and "KEEP_POD" in kept


def test_curves_are_checked_only_when_they_were_to_be_pushed(pod):
    calls, _, _ = pod(PUSH_WEIGHTS="1")
    assert calls[0] == "artifacts verify runs/e1_t_a-1/align runs/e1_t_a-1/rx4"
    (pod.dir / "calls").unlink()
    calls, _, _ = pod(PUSH_WEIGHTS="0")   # an adapter nobody pushed still keeps the pod: it is checked whatever the setting
    assert calls[0] == "artifacts verify runs/e1_t_a-1/align"


def test_a_passing_command_does_not_keep_the_pod_and_both_forms_of_the_cli_work(pod):
    calls, _, out = pod(OTHER="90 80 bash -c tail /workspace/e68.log", OTHER_FOR="1", RUNPODCTL="new")
    assert calls[-3:] == ["remove pod pod123", "pod delete pod123", "sleep 30"], out
    (pod.dir / "calls").unlink()
    _, kept, _ = pod(RUNPODCTL="broken")
    assert "by hand" in kept


def test_ready_only_reads(pod):
    for env, want in (({}, "ready: pod pod123"), ({"RUNPODCTL": "new"}, "ready"), ({"RUNPODCTL": "broken"}, "may fail"), ({"SAL_PID1_ENV": "/dev/null"}, "NOT possible")):
        calls, kept, out = pod("scripts/jobs/self_remove.sh", "--ready", **env)
        assert want in out and not removed(calls) and kept is None and "secret-key" not in out


@pytest.mark.skipif(sys.platform == "darwin", reason="then_push.sh needs GNU find and bash 4")
@pytest.mark.parametrize("env, job, gone", [({}, "exit 0", True), ({"SELF_STOP": "0"}, "exit 0", False), ({}, "exit 2", False), ({"FAIL": "results"}, "exit 0", False)])
def test_the_wrapper_end_to_end(pod, env, job, gone):
    """then_push.sh around a small job: pushes, writes its marker, then removes the pod by default and only when all went well."""
    (pod.dir / "env.sh").write_text("")
    for d in (pod.repo / "runs").rglob("*"):
        os.utime(d, (1, 1))
    os.utime(pod.repo / "runs", (1, 1))
    calls, kept, out = pod("scripts/jobs/then_push.sh", "bash", "-c", f"mkdir -p runs/e2_t_b-1/align/lora; echo 1 > runs/e2_t_b-1/align/lora/w; echo 1 > runs/e2_t_b-1/r.json; {job}", **env)
    assert removed(calls) == gone, out
    assert (pod.dir / ("PUSH_FAILED" if "FAIL" in env else "PUSH_DONE")).exists() and not list(pod.dir.glob(".job_start.*"))
    if gone:
        assert "artifacts push runs/e2_t_b-1/align --weights-only" in calls and "artifacts verify runs/e2_t_b-1/align" in calls
        assert "ready: pod pod123" in out
    if job == "exit 2":
        assert "exited 2" in kept
