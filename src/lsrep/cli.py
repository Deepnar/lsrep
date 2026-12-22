"""The `lsrep` command."""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import __version__, data, memory as M, run, score
from .llm import LOCAL, Model


def options(pairs):
    out = {}
    for p in pairs or ():
        k, sep, v = p.partition("=")
        if not sep:
            raise SystemExit(f"--option {p}: write it as name=value")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def model(args, role):
    name = getattr(args, role)
    return name and Model(name, getattr(args, f"{role}_url"), getattr(args, f"{role}_key_env"), json.loads(getattr(args, f"{role}_extra") or "{}"))


def cmd_list(args):
    print("suites: " + "; ".join(f"{k} = {' '.join(v)}" for k, v in data.SUITES.items()) + "\n")
    print(f"{'history':<9}{'turns':>7}{'questions':>11}{'asked':>7}{'checkpoints':>13}")
    for name in data.suite(args.suite):
        h = data.load(name)
        print(f"{name:<9}{len(h.turns):>7}{len({a.family for a in h.asks}):>11}{len(h.asks):>7}{len({a.checkpoint for a in h.asks}):>13}")


def cmd_check(args):
    """A few made-up exchanges: does the memory take them, and does it give anything back?"""
    start = datetime(2026, 1, 5, 9, tzinfo=timezone.utc)
    said = [("My sister's cat is called Biscuit.", "Noted: Biscuit is a fine name."),
            ("The kiln shelf order is due on 12 March.", "I'll remember 12 March."),
            ("The kiln order moved: it is due on 19 March now.", "Updated to 19 March.")]
    driver = run.make_memory(args.memory, "check", options(args.option), Path(args.out) if args.out else Path("runs/check"))
    try:
        for n, (u, a) in enumerate(said, 1):
            driver.call("add", M.Turn(n, start + timedelta(days=n), u, a))
        found = driver.recall("when is the kiln order due?", start + timedelta(days=9))
    finally:
        driver.close()
    for p in found:
        print(f"  turns {p.turns or '?'}: {p.text[:150]}")
    if not found:
        raise SystemExit("recall() gave nothing back. That is allowed, but check it is what you expect.")
    named = {t for p in found for t in p.turns}
    if not named:
        print("OK, but no piece names its turns: LSREP can grade answers, not tell whether the evidence was found.")
    elif not named <= {1, 2, 3}:
        raise SystemExit(f"turns {sorted(named - {1, 2, 3})} do not exist: `turns` must be the turn numbers given to add()")
    else:
        print("OK: the memory stores, recalls and names its turns.")


def cmd_run(args):
    out, names = Path(args.out), data.suite(args.suite)
    answerer, judge = model(args, "answer"), model(args, "judge")
    if judge and not answerer and not (out / "run.json").exists():
        raise SystemExit("--judge needs answers: give --answer too")
    run.settle(out, dict(lsrep=__version__, data=data.REVISION, memory=args.memory, options=options(args.option), limit=args.limit,
                         answer=answerer and answerer.describe(), judge=judge and judge.describe()))
    for name in names:
        run.replay(name, args.memory, out, options(args.option), args.limit)
    if answerer:
        sizes = [run.size(n, out) for n in names]
        run.say(f"to answer: {sum(n for n, _ in sizes):,} questions, {sum(t for _, t in sizes):,} prompt tokens with {answerer.name}"
                + (f"; then one {judge.name} call each to grade" if judge else ""))
        for name in names:
            run.answer(name, out, answerer, args.workers)
    if judge:
        for name in names:
            run.judge(name, out, judge, args.workers)
    text = score.report(score.outcomes(out, names))
    (out / "REPORT.md").write_text(text + "\n")
    print(text)


def ran(out):
    return [d.name for d in sorted(Path(out).iterdir()) if (d / "recalled.jsonl").exists()]


def cmd_report(args):
    print(score.report(score.outcomes(Path(args.run), ran(args.run))))


def cmd_compare(args):
    print(score.compare(*(score.outcomes(Path(p), ran(p)) for p in (args.first, args.second)), *(Path(p).name for p in (args.first, args.second))))


def cmd_paper(args):
    from lsrep_paper.check import main as check
    return check(args.records, args.suite)


def main(argv=None):
    p = argparse.ArgumentParser(prog="lsrep", description="Test a conversational memory on long histories whose facts change.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("list", help="the histories and their sizes")
    a.add_argument("--suite", default="all")
    a.set_defaults(do=cmd_list)
    a = sub.add_parser("check", help="try a memory on three made-up exchanges")
    a.add_argument("memory")
    a.add_argument("--option", action="append", metavar="NAME=VALUE")
    a.add_argument("--out", help="folder for the memory's own files (default runs/check)")
    a.set_defaults(do=cmd_check)
    a = sub.add_parser("run", help="test a memory; the same command continues a stopped run")
    a.add_argument("memory", help="vector, long, recent, module:Class, or http://host:port")
    a.add_argument("--suite", default="lite", help="lite, synthetic, people, all, or names such as S3,DEMAND (default lite)")
    a.add_argument("--out", required=True)
    a.add_argument("--option", action="append", metavar="NAME=VALUE", help="an argument for the memory, e.g. budget=2000")
    a.add_argument("--limit", type=int, help="only the first N turns of each history: a trial, not a result")
    a.add_argument("--workers", type=int, default=4, help="model calls at once")
    for role, what in (("answer", "answers the questions"), ("judge", "grades the answers")):
        a.add_argument(f"--{role}", metavar="MODEL", help=f"the model that {what}; without it, only the evidence is scored")
        a.add_argument(f"--{role}-url", default=LOCAL, help="OpenAI-compatible address (default: local Ollama)")
        a.add_argument(f"--{role}-key-env", default="OPENAI_API_KEY", metavar="NAME", help="environment variable holding the key")
        a.add_argument(f"--{role}-extra", metavar="JSON", help="more request fields")
    a.set_defaults(do=cmd_run)
    a = sub.add_parser("report", help="the scores of a run")
    a.add_argument("run")
    a.set_defaults(do=cmd_report)
    a = sub.add_parser("compare", help="one run minus another, paired")
    a.add_argument("first")
    a.add_argument("second")
    a.set_defaults(do=cmd_compare)
    a = sub.add_parser("paper", help="recompute the paper's LSREP numbers from its published records")
    a.add_argument("--records", help="a folder with the .tar.zst records (default: download from Hugging Face)")
    a.add_argument("--suite", default="all")
    a.set_defaults(do=cmd_paper)
    args = p.parse_args(argv)
    return args.do(args) or 0


if __name__ == "__main__":
    sys.exit(main())
