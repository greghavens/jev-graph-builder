"""`jev-graph-builder` command line (§15).

Every command prints JSON on stdout so it can be scripted; logs go to stderr.
`--harness claude_code|codex|auto` overrides the harness per command.
`--device auto|cpu|cuda[:N]` picks where embedding and candidate kNN run.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Optional

import typer

from jev_graph_builder.app import Runtime, jev_lint_fn, runtime
from jev_graph_builder.config import Settings, write_config
from jev_graph_builder.pipeline.common import Context, RunOptions, ensure_corpus, run_stage

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
registry_app = typer.Typer(no_args_is_help=True, help="Registry versions: diff, lint, approve, activate.")
qs_app = typer.Typer(no_args_is_help=True, help="Question sets: draft, report (§7.3).")
audit_app = typer.Typer(no_args_is_help=True, help="Audits: drift, graph (§16).")
train_app = typer.Typer(no_args_is_help=True, help="Training sets from the graph (Q&A spec §2): build, export.")
app.add_typer(registry_app, name="registry")
app.add_typer(qs_app, name="qs")
app.add_typer(audit_app, name="audit")
app.add_typer(train_app, name="train")

_state: dict[str, Any] = {"harness": None, "device": None}

HarnessOpt = typer.Option(None, "--harness", help="claude_code | codex | auto")
DeviceOpt = typer.Option(None, "--device", help="auto | cpu | cuda[:N] (embedding and candidate kNN)")


def _echo(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, sort_keys=True, default=str, ensure_ascii=False))


def _settings() -> Settings:
    return Settings(**({"device": _state["device"]} if _state["device"] else {}))


def _run(fn: Callable[[Context], Awaitable[Any]], harness: str | None = None, migrate_db: bool = True) -> Any:
    async def go() -> Any:
        async with runtime(_settings(), harness or _state["harness"], migrate_db=migrate_db) as ctx:
            return await fn(ctx)

    return asyncio.run(go())


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


@app.callback()
def main(harness: Optional[str] = HarnessOpt, device: Optional[str] = DeviceOpt) -> None:
    _state["harness"] = harness
    _state["device"] = device


# ------------------------------------------------------------------ setup


@app.command()
def init(corpus: str = typer.Option(..., "--corpus"), db: str = typer.Option(..., "--db", help="Postgres DSN"),
         registry: Path = typer.Option(Path("registry"), "--registry")) -> None:
    """Write the config file, create the schema (migrations generated from the embedding profile) and the corpus row."""
    path = write_config({"corpus": corpus, "dsn": db, "registry_path": str(registry)})

    async def go(ctx: Context) -> dict[str, Any]:
        from jev_graph_builder.store import migrate

        await ensure_corpus(ctx)
        current, latest = await migrate.status(ctx.db)
        return {"config": str(path), "corpus": corpus, "schema_version": current, "latest": latest,
                "registry_version": ctx.registry_version}

    _echo(_run(go))


@app.command()
def bootstrap(paths: list[str] = typer.Argument(None, help="Defaults to corpus.yaml doc_sources")) -> None:
    """S0: the harness drafts the Registry from a corpus sample, Jev verifies it, a proposal is staged."""
    from jev_graph_builder.pipeline.s0_bootstrap import BootstrapStage

    async def go(ctx: Context) -> Any:
        return await BootstrapStage().run(ctx, paths or ctx.reg.corpus["doc_sources"])

    _echo(_run(go))


@app.command()
def build(docs: list[str] = typer.Argument(..., help="Document files or directories"),
          corpus: Optional[str] = typer.Option(None, "--corpus", help="Corpus id (default: the config file's)"),
          db: Optional[str] = typer.Option(None, "--db", help="Postgres DSN (default: the config file's; with none, a local pgvector container is started)"),
          work_dir: Optional[Path] = typer.Option(None, "--work-dir", help="Directory for build state; created on first use"),
          registry: Optional[Path] = typer.Option(None, "--registry", help="Registry directory (default: the config file's)"),
          by: Optional[str] = typer.Option(None, "--by", help="Approver recorded at the gates (default: the OS user)"),
          stop_after: Optional[str] = typer.Option(None, "--stop-after",
                                                   help="Stop after this stage (bootstrap, ingest, segment, ...); re-run to continue")) -> None:
    """Everything, in one command: S0 Registry draft, S1..S7, verification.

    The only input asked for afterwards is approval of the drafted Registry. Re-running resumes
    where it stopped.
    """
    import getpass

    from jev_graph_builder.build import STOPPED_AS_ASKED, Builder, check_stop_after, configure

    check_stop_after(stop_after)
    if work_dir is not None:
        docs = [str(Path(doc).absolute()) for doc in docs]
        if registry is not None:
            registry = registry.absolute()
        work_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(work_dir)
    configure(docs, corpus, db, registry, _state["harness"])

    def approver(kind: str, shown: dict[str, Any]) -> bool:
        typer.echo(json.dumps(shown, indent=2, sort_keys=True, default=str, ensure_ascii=False), err=True)
        what = f"proposal {shown['proposal']}" if "proposal" in shown else f"results of stage {shown.get('stage')}"
        return typer.confirm(f"Approve the {kind} {what}?", default=False, err=True)

    def progress(phase: str, info: dict[str, Any]) -> None:
        typer.echo(json.dumps({"phase": phase, **info}, sort_keys=True, default=str, ensure_ascii=False), err=True)

    builder = Builder(list(docs), _state["harness"], approver, by or getpass.getuser(), progress, stop_after=stop_after)
    report = asyncio.run(builder.run())
    _echo(report.as_dict())
    if not report.ok and (report.stopped or {}).get("reason") != STOPPED_AS_ASKED:
        raise typer.Exit(code=1)


# --------------------------------------------------------------- registry


def _active_root() -> Path:
    return _settings().resolved_registry()


@registry_app.command("diff")
def registry_diff(version: str) -> None:
    from jev_graph_builder.registry.versioning import diff_trees, get_proposal

    proposal = get_proposal(_active_root(), version)
    typer.echo(diff_trees(_active_root(), proposal.path) or "(no changes)")


@registry_app.command("list")
def registry_list() -> None:
    from jev_graph_builder.registry.versioning import list_proposals

    _echo([p.version for p in list_proposals(_active_root())])


@registry_app.command("lint")
def registry_lint(version: Optional[str] = typer.Argument(None, help="A proposal; default the active Registry"),
                  jev: bool = typer.Option(True, "--jev/--no-jev", help="Also run the Jev lint (QS.lint_question)")) -> None:
    from jev_graph_builder.registry.lint import lint_registry, lint_with_jev
    from jev_graph_builder.registry.loader import Registry
    from jev_graph_builder.registry.versioning import get_proposal

    root = get_proposal(_active_root(), version).path if version else _active_root()
    reg = Registry(root)
    report = lint_registry(reg)
    if not report.errors and jev:
        report.extend(_run(lambda ctx: lint_with_jev(reg, jev_lint_fn(ctx.jev, ctx.db))))
    _echo({"registry": reg.version, "errors": report.errors, "warnings": report.warnings})
    if report.errors:
        raise typer.Exit(code=1)


@registry_app.command("approve")
def registry_approve(version: str, by: str = typer.Option(..., "--by", help="Approver (recorded)"),
                     note: Optional[str] = typer.Option(None, "--note")) -> None:
    """The human gate (§7.3 step 5, §8.1 step 6): lint must pass before approval."""
    from jev_graph_builder.registry import gate
    from jev_graph_builder.registry.versioning import get_proposal

    proposal = get_proposal(_active_root(), version)
    try:
        _echo(_run(lambda ctx: gate.approve(ctx, proposal, by, note)))
    except gate.GateError as exc:
        _fail(str(exc))


@registry_app.command("activate")
def registry_activate(version: str) -> None:
    """Activate an approved proposal; downstream items become stale through their dependency hashes (§14.3)."""
    from jev_graph_builder.registry import gate
    from jev_graph_builder.registry.versioning import get_proposal

    proposal = get_proposal(_active_root(), version)
    try:
        _echo(_run(lambda ctx: gate.activate(ctx, proposal), migrate_db=False))
    except gate.GateError as exc:
        _fail(str(exc))


# -------------------------------------------------------------- question sets


@qs_app.command("draft")
def qs_draft(name: str, decision: Optional[str] = typer.Option(None, "--decision", help="Required for a new question set")) -> None:
    from jev_graph_builder.calibrate.author import QuestionSetAuthor

    async def go(ctx: Context) -> dict[str, Any]:
        report = await QuestionSetAuthor(ctx.reg, ctx.db, ctx.jobs, ctx.corpus_id).draft(name, decision, [])
        return report.as_dict()

    out = _run(go)
    _echo(out)
    if not out["ok"]:
        raise typer.Exit(code=1)


@qs_app.command("report")
def qs_report(name: str) -> None:
    """Live accept and reject rates of a question set."""
    from jev_graph_builder.audit.report import outcome_rates

    async def go(ctx: Context) -> dict[str, Any]:
        qs = ctx.reg.question_set(name)
        return {"question_set": qs.ref, "outcomes": [r for r in await outcome_rates(ctx.db) if r["question_set"] == qs.ref]}

    _echo(_run(go))


# --------------------------------------------------------------- pipeline


def _opts(limit: int | None, sample: float | None, dry_run: bool, resume: bool, concurrency: int | None) -> RunOptions:
    return RunOptions(limit=limit, sample=sample, dry_run=dry_run, resume_only=resume, concurrency=concurrency)


LimitOpt = typer.Option(None, "--limit")
SampleOpt = typer.Option(None, "--sample", help="Deterministic fraction of items (0..1]")
DryOpt = typer.Option(False, "--dry-run")
ResumeOpt = typer.Option(False, "--resume", help="Only finish items an earlier run left unfinished")
ConcOpt = typer.Option(None, "--concurrency")


@app.command()
def ingest(paths: list[str], limit: Optional[int] = LimitOpt, sample: Optional[float] = SampleOpt,
           dry_run: bool = DryOpt, resume: bool = ResumeOpt, concurrency: Optional[int] = ConcOpt) -> None:
    """S1: parse, normalize and triage documents."""
    from jev_graph_builder.pipeline.s1_ingest import IngestStage

    async def go(ctx: Context) -> Any:
        ctx.cache["ingest_paths"] = paths
        report = await run_stage(ctx, IngestStage(), _opts(limit, sample, dry_run, resume, concurrency), {"paths": paths})
        return report.as_dict()

    _echo(_run(go))


@app.command()
def run(stage: Optional[str] = typer.Argument(None), all_stages: bool = typer.Option(False, "--all"),
        limit: Optional[int] = LimitOpt, sample: Optional[float] = SampleOpt, dry_run: bool = DryOpt,
        resume: bool = ResumeOpt, concurrency: Optional[int] = ConcOpt) -> None:
    """Run one graph stage, or S1..S7 in order (`--all`). Idempotent; resumes from the ledger."""
    from jev_graph_builder.pipeline.stages import graph_stage_by_name, graph_stages

    if not all_stages and not stage:
        _fail("give a stage name or --all")
    stages = graph_stages() if all_stages else [graph_stage_by_name(stage)]  # type: ignore[arg-type]
    opts = _opts(limit, sample, dry_run, resume, concurrency)

    async def go(ctx: Context) -> Any:
        reports = []
        for st in stages:
            rep = await run_stage(ctx, st, opts, {"limit": limit, "sample": sample})
            reports.append(rep.as_dict())
            if rep.paused:
                break
        return reports

    _echo(_run(go))


@app.command()
def plan() -> None:
    """What would run (missing / stale / failed / pending per stage) and the time estimate (§18)."""
    from jev_graph_builder.pipeline.stages import graph_stages
    from jev_graph_builder.planner import build_plan

    async def go(ctx: Context) -> Any:
        p = await build_plan(ctx, graph_stages())
        return {"stages": [s.as_dict() for s in p.stages], "totals": p.totals()}

    _echo(_run(go))


# ------------------------------------------------------------------- training


@train_app.command("build")
def train_build(templates: list[str] = typer.Argument(None, help="Templates to build (default: corpus.yaml training_templates)"),
                limit: Optional[int] = LimitOpt, sample: Optional[float] = SampleOpt, dry_run: bool = DryOpt,
                resume: bool = ResumeOpt, concurrency: Optional[int] = ConcOpt) -> None:
    """S8: generate, filter, dedup and split training examples. Idempotent; resumes from the ledger."""
    from jev_graph_builder.pipeline.s8_training import DerivedTrainingStage, TrainingStage

    opts = _opts(limit, sample, dry_run, resume, concurrency)

    async def go(ctx: Context) -> Any:
        unknown = sorted(set(templates or []) - set(ctx.reg.training_template_names()))
        if unknown:
            raise typer.BadParameter(f"unknown training templates: {', '.join(unknown)}; known: {', '.join(ctx.reg.training_template_names())}")
        if templates:
            ctx.cache["train_only"] = list(templates)
        reports = []
        for st in (TrainingStage(), DerivedTrainingStage()):
            rep = await run_stage(ctx, st, opts, {"templates": templates, "limit": limit, "sample": sample})
            reports.append(rep.as_dict())
            if rep.paused:
                break
        return reports

    _echo(_run(go))


@train_app.command("export")
def train_export(out: Path = typer.Option(Path("training-export"), "--out", help="Output directory"),
                 fmt: str = typer.Option("jsonl", "--format", help="jsonl | parquet | hf"),
                 templates: list[str] = typer.Option(None, "--template", help="Only these templates (repeatable)")) -> None:
    """Write accepted examples per template and split, each with full provenance (R-090)."""
    from jev_graph_builder.pipeline.s8_training import export

    _echo(_run(lambda ctx: export(ctx, out, fmt, list(templates) if templates else None), migrate_db=False))


# ------------------------------------------------------------------- query


@app.command()
def search(query: str, k: Optional[int] = typer.Option(None, "-k")) -> None:
    from jev_graph_builder.query.search import search as do_search

    _echo(_run(lambda ctx: do_search(ctx, query, k), migrate_db=False))


@app.command()
def serve(port: int = typer.Option(..., "--port"), host: str = typer.Option("127.0.0.1", "--host")) -> None:
    """HTTP API (§9). Uses `JGB_READER_DSN` when set (least privilege, §17)."""
    import uvicorn

    from jev_graph_builder.query.http_api import create_app

    uvicorn.run(create_app(*_reader_context()), host=host, port=port)


@app.command()
def mcp(transport: str = typer.Option("stdio", "--transport", help="stdio | streamable-http"),
        port: Optional[int] = typer.Option(None, "--port", help="required for streamable-http"),
        host: str = typer.Option("127.0.0.1", "--host", help="streamable-http only"),
        name: Optional[str] = typer.Option(None, "--name", help="server name the session sees (default: mcp_name setting)")) -> None:
    """MCP server: `graph_context` and `search` tools for Claude Code, Codex or OpenCode sessions.
    Uses `JGB_READER_DSN` when set (least privilege, §17)."""
    from jev_graph_builder.query.mcp_server import create_server, instructions_for
    from jev_graph_builder.registry.loader import Registry

    from jev_graph_builder import mcp_auth

    settings = _settings()
    oauth = mcp_auth.from_env(os.environ.get("JGB_READER_DSN") or settings.dsn) if transport == "streamable-http" else None
    server = create_server(name or settings.mcp_name, instructions_for(Registry(settings.resolved_registry())), *_reader_context(),
                           oauth=oauth)
    if transport == "stdio":
        server.run("stdio")
    elif transport == "streamable-http" and port:
        from urllib.parse import urlparse

        from mcp.server.transport_security import TransportSecuritySettings

        # Behind a public HTTPS proxy the Host header is the public name, not the bind address.
        security = TransportSecuritySettings(allowed_hosts=[urlparse(oauth.public_url).netloc]) if oauth else None
        server.run("streamable-http", host=host, port=port, transport_security=security)
    else:
        _fail(f"--transport {transport!r} needs to be stdio, or streamable-http with --port")


@app.command("install-mcp")
def install_mcp(client: str = typer.Option("claude", "--client", help="claude | pi | opencode | triggerfish"),
                name: Optional[str] = typer.Option(None, "--name", help="server name the session sees (default: mcp_name setting)"),
                repo: Optional[Path] = typer.Option(None, "--repo", help="repo whose sessions get the server (claude, opencode)"),
                user: bool = typer.Option(False, "--user", help="every session of this user instead of one repo"),
                classification: str = typer.Option("INTERNAL", "--classification",
                                                   help="PUBLIC | INTERNAL | CONFIDENTIAL | RESTRICTED (Triggerfish only)")) -> None:
    """Register this build directory's graph as an MCP server with an agent client, in one repo (`--repo`) or
    for every session (`--user`), replacing one of the same name. Run it where you ran `build`."""
    from jev_graph_builder.config import CONFIG_FILE_ENV, DEFAULT_CONFIG_FILE
    from jev_graph_builder.mcp_install import InstallError, Server, install

    if (repo is None) == (not user):
        _fail("give one of --repo PATH or --user")
    config = Path(os.environ.get(CONFIG_FILE_ENV, DEFAULT_CONFIG_FILE)).resolve()
    if not config.is_file():
        _fail(f"no {config.name} in {config.parent}: run install-mcp in the directory you ran build in")
    settings = _settings()
    server = Server(name or settings.mcp_name, Path(sys.argv[0]).resolve(), config, settings.resolved_registry())
    try:
        result = install(client, server, repo.resolve() if repo else None, classification)
    except InstallError as exc:
        _fail(str(exc))
    _echo({"name": server.name, **result, "config": str(config), "registry": str(server.registry)})


def _reader_context() -> tuple[Callable[[], Awaitable[Context]], Callable[[Context], Awaitable[None]]]:
    """Open/close a query-time Context, on `JGB_READER_DSN` when set, without migrating the schema."""
    settings = _settings()
    reader = os.environ.get("JGB_READER_DSN")
    if reader:
        settings = settings.model_copy(update={"dsn": reader})
    runtimes: dict[int, Runtime] = {}

    async def open_ctx() -> Context:
        rt = Runtime(settings, _state["harness"])
        ctx = await rt.open(migrate_db=False)
        runtimes[id(ctx)] = rt
        return ctx

    async def close_ctx(ctx: Context) -> None:
        await runtimes.pop(id(ctx)).close()

    return open_ctx, close_ctx


# ------------------------------------------------------------------- audit


@audit_app.command("drift")
def audit_drift() -> None:
    """Re-ask a sample of stored decisions against the live model (§13.3)."""
    from jev_graph_builder.pipeline.s7_audit import AuditStage

    async def go(ctx: Context) -> Any:
        run_id = await ctx.ledger.start_run("audit_drift", {}, ctx.registry_version, "")
        ctx.set_run(run_id)
        out = await AuditStage().drift(ctx)
        await ctx.ledger.finish_run(run_id, "done", out or {})
        return out

    _echo(_run(go))


@audit_app.command("graph")
def audit_graph(limit: Optional[int] = LimitOpt) -> None:
    """P3 (every graph element carries its verifying decision) and graph shape."""
    from jev_graph_builder.audit.report import edge_verification_violations, graph_summary, p3_violations

    async def go(ctx: Context) -> Any:
        return {"summary": await graph_summary(ctx.db, ctx.corpus_id),
                "p3": await p3_violations(ctx.reg, ctx.db, ctx.corpus_id, limit),
                "edge_verification": await edge_verification_violations(ctx.reg, ctx.db, ctx.corpus_id)}

    _echo(_run(go, migrate_db=False))


@app.command()
def status() -> None:
    """Per-stage counts, accept / reject rates, alerts (§16)."""
    from jev_graph_builder.audit.report import alerts, outcome_rates, stage_counts, verification_pass_rate

    async def go(ctx: Context) -> Any:
        return {
            "registry_version": ctx.registry_version, "jev_model": ctx.jev.provider.model,
            "stages": await stage_counts(ctx.db),
            "outcomes": await outcome_rates(ctx.db),
            "harness_verification": await verification_pass_rate(ctx.reg, ctx.db),
            "alerts": await alerts(ctx.db, ctx.reg.policy("status.alerts_shown")),
        }

    _echo(_run(go, migrate_db=False))



@app.command("refresh-metadata")
def refresh_metadata(apply: bool = typer.Option(False, "--apply", help="Write the changes (default: report them only)")) -> None:
    """Recompute document and chunk metadata with the current code. No Jev calls; text, IDs, embeddings, entities
    and links are untouched. Without --apply it only reports what would change."""
    from jev_graph_builder.pipeline.refresh_meta import refresh_metadata as refresh

    _echo(_run(lambda ctx: refresh(ctx, apply)))


TargetOpt = typer.Option("postgres", "--target", help="postgres | cloudflare")
ToOpt = typer.Option(None, "--to", envvar="JGB_PUBLISH_DSN", show_envvar=True,
                     help="postgres: DSN of the database the hosted server reads (keep the password out of shell history: set JGB_PUBLISH_DSN)")
NameOpt = typer.Option(None, "--name", help="cloudflare: Worker name (default: mcp_name setting)")
AllowOpt = typer.Option(None, "--allow-github-users",
                        help="cloudflare: comma-separated GitHub logins allowed to sign in (default: $MCP_ALLOWED_GITHUB_USERS)")


def _check_target(target: str, to: str | None) -> None:
    if target not in ("postgres", "cloudflare"):
        _fail(f"--target {target!r} needs to be postgres or cloudflare")
    if target == "postgres" and not to:
        _fail("--target postgres needs --to (or $JGB_PUBLISH_DSN)")


async def _publish(ctx: Context, target: str, to: str | None, name: str | None, allow_github_users: str | None) -> Any:
    from jev_graph_builder.app import migration_params

    if target == "cloudflare":
        from jev_graph_builder.cloudflare.publish import publish as to_cloudflare

        return await to_cloudflare(ctx, name or ctx.settings.mcp_name, allow_github_users)
    from jev_graph_builder.store.publish import publish as to_postgres

    return await to_postgres(ctx.db, migration_params(ctx.reg, ctx.settings), to, ctx.reg.policy("publish.postgres.index_memory"))


def _run_publishing(go: Callable[[Context], Awaitable[Any]]) -> Any:
    from jev_graph_builder.cloudflare.publish import CloudflareError
    from jev_graph_builder.store.publish import PublishError

    try:
        return _run(go, migrate_db=False)
    except (PublishError, CloudflareError) as exc:
        _fail(str(exc))


@app.command()
def publish(target: str = TargetOpt, to: Optional[str] = ToOpt, name: Optional[str] = NameOpt,
            allow_github_users: Optional[str] = AllowOpt) -> None:
    """Copy the graph to where a hosted query server reads it. postgres: loaded into `<name>_next`, the MCP sign-ins
    carried over, then swapped in; the database it replaces stays as `<name>_prev`. cloudflare: a new D1 database and
    Vectorize index, then the Worker is deployed pointing at them; the previous ones are kept. Both resume when rerun."""
    _check_target(target, to)
    _echo(_run_publishing(lambda ctx: _publish(ctx, target, to, name, allow_github_users)))


@app.command()
def update(paths: list[str] = typer.Argument(None, help="New or changed document files"),
           paths_file: Optional[Path] = typer.Option(None, "--paths-file", help="A file listing document paths, one per line"),
           target: Optional[str] = typer.Option(None, "--target", help="Publish afterwards: postgres | cloudflare (default: don't publish)"),
           to: Optional[str] = ToOpt, name: Optional[str] = NameOpt, allow_github_users: Optional[str] = AllowOpt) -> None:
    """Bring the graph up to date with new or changed documents, unattended: S1 ingest of the given paths, S2..S7,
    the metadata refresh, then (with --target) publish. Documents whose path is already in the graph replace their
    old version when their text changed. Nothing is published unless every stage finished with no failed items;
    the exit code is non-zero then, and rerunning resumes."""
    from jev_graph_builder.pipeline.update import update_graph

    docs = list(paths or [])
    if paths_file:
        docs += [line.strip() for line in paths_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if target:
        _check_target(target, to)

    result = _run(lambda ctx: update_graph(ctx, docs))
    if not result["ok"]:
        _echo(result)
        _fail("a stage paused or had failed items; nothing was published. Rerun to resume.")
    if target:
        result["publish"] = _run_publishing(lambda ctx: _publish(ctx, target, to, name, allow_github_users))
    _echo(result)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
