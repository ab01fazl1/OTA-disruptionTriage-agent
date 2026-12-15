"""Automated evaluation harness & CLI comparing Naive vs. RAG-only vs. Hybrid MCP+Guardrail.

Usage:
    python3 -m src.eval.runner --split heldout --backend offline
    LLM_BASE_URL=... LLM_MODEL=... LLM_API_KEY=... python3 -m src.eval.runner --split heldout --backend openai
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.agent.guardrails import verify_reply
from src.eval.baselines import (
    GroundedTemplateLLM,
    HybridMCPSystem,
    NaivePromptSystem,
    OfflineNaiveBaseline,
    OfflineRAGBaseline,
    RAGOnlySystem,
    TriageSystem,
    booking_from_dict,
)
from src.llm.client import OpenAICompatibleClient
from src.policy.engine import evaluate_policy

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class SystemMetrics:
    system_name: str
    total_cases: int
    action_accuracy: float
    queue_accuracy: float
    refund_math_exactness: float
    refund_math_cases: int
    guardrail_pass_rate: float
    hallucination_rate: float
    guardrail_retry_rate: float
    fallback_rate: float
    p50_latency_ms: int
    p95_latency_ms: int
    total_cost_usd: float
    cost_per_ticket_usd: float
    by_failure_mode: Dict[str, float] = field(default_factory=dict)
    top_failures: List[Dict[str, Any]] = field(default_factory=list)


def load_split(split: str, data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    base = data_dir or (ROOT / "data")
    path = base / f"eval_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(values: Sequence[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct) - 1))
    return ordered[idx]


def evaluate_system(
    system: TriageSystem,
    cases: Sequence[Dict[str, Any]],
    verbose: bool = False,
) -> SystemMetrics:
    action_ok = 0
    queue_ok = 0
    refund_cases = 0
    refund_ok = 0
    guardrail_ok = 0
    retries = 0
    fallbacks = 0
    latencies: List[int] = []
    total_cost = 0.0

    mode_total: Dict[str, int] = defaultdict(int)
    mode_ok: Dict[str, int] = defaultdict(int)
    failures: List[Dict[str, Any]] = []

    total = len(cases)
    for idx, case in enumerate(cases, start=1):
        pred = system.predict(case)
        latencies.append(pred.latency_ms)
        total_cost += pred.cost_usd
        if pred.attempts > 1:
            retries += 1
        if pred.fallback_triggered:
            fallbacks += 1

        act_match = pred.action == case["expected_action"]
        q_match = pred.queue == case["expected_queue"]
        action_ok += int(act_match)
        queue_ok += int(q_match)

        mode = case["failure_mode"]
        mode_total[mode] += 1
        mode_ok[mode] += int(act_match and q_match)

        # Exact Toman refund check on every case where ground truth expects a refund quote
        exp_ref = case.get("expected_refund_toman")
        ref_match = True
        if exp_ref is not None:
            refund_cases += 1
            ref_match = pred.refund_toman == exp_ref
            refund_ok += int(ref_match)

        # Ground-truth guardrail verification on the drafted reply
        gt_decision = evaluate_policy(case["message_text"], booking_from_dict(case.get("booking")))
        g_res = verify_reply(pred.reply_fa, gt_decision)
        guardrail_ok += int(g_res.passed)

        if verbose:
            status = "OK" if (act_match and q_match and ref_match and g_res.passed) else "FAIL"
            retry_tag = f" retries={pred.attempts - 1}" if pred.attempts > 1 else ""
            fb_tag = " FALLBACK" if pred.fallback_triggered else ""
            print(f"[{system.name}] {idx}/{total} {case['case_id']} -> {status} ({pred.latency_ms}ms{retry_tag}{fb_tag})", flush=True)

        if not (act_match and q_match and ref_match and g_res.passed):
            failures.append({
                "case_id": case["case_id"],
                "failure_mode": mode,
                "expected": {"action": case["expected_action"], "queue": case["expected_queue"], "refund": exp_ref},
                "got": {"action": pred.action, "queue": pred.queue, "refund": pred.refund_toman},
                "guardrail_violations": g_res.violations,
            })

    n = max(1, len(cases))
    g_rate = guardrail_ok / n
    return SystemMetrics(
        system_name=system.name,
        total_cases=len(cases),
        action_accuracy=round(action_ok / n, 4),
        queue_accuracy=round(queue_ok / n, 4),
        refund_math_exactness=round(refund_ok / refund_cases, 4) if refund_cases else 1.0,
        refund_math_cases=refund_cases,
        guardrail_pass_rate=round(g_rate, 4),
        hallucination_rate=round(1.0 - g_rate, 4),
        guardrail_retry_rate=round(retries / n, 4),
        fallback_rate=round(fallbacks / n, 4),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_cost_usd=round(total_cost, 6),
        cost_per_ticket_usd=round(total_cost / n, 6),
        by_failure_mode={m: round(mode_ok[m] / mode_total[m], 4) for m in sorted(mode_total)},
        top_failures=failures[:8],
    )


def render_markdown_table(results: Sequence[SystemMetrics]) -> str:
    lines = [
        "| System | Action Acc | Queue Acc | Refund Math | Hallucination | Retries | Fallbacks | p95 (ms) | Cost/Ticket |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.system_name} | {r.action_accuracy * 100:.1f}% | {r.queue_accuracy * 100:.1f}% | "
            f"{r.refund_math_exactness * 100:.1f}% | {r.hallucination_rate * 100:.1f}% | "
            f"{r.guardrail_retry_rate * 100:.1f}% | {r.fallback_rate * 100:.1f}% | "
            f"{r.p95_latency_ms} | ${r.cost_per_ticket_usd:.5f} |"
        )
    return "\n".join(lines)


def _stratified_sample(cases: Sequence[Dict[str, Any]], per_mode: int) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = defaultdict(int)
    selected: List[Dict[str, Any]] = []
    for c in cases:
        m = c["failure_mode"]
        if counts[m] < per_mode:
            selected.append(c)
            counts[m] += 1
    return selected


def run_benchmark(
    split: str = "heldout",
    backend: str = "offline",
    limit: Optional[int] = None,
    per_mode: Optional[int] = None,
    delay_s: float = 0.0,
    verbose: bool = False,
) -> List[SystemMetrics]:
    cases = load_split(split)
    if per_mode is not None:
        cases = _stratified_sample(cases, per_mode)
    if limit is not None:
        cases = cases[:limit]

    if backend == "offline":
        systems: List[TriageSystem] = [
            OfflineNaiveBaseline(),
            OfflineRAGBaseline(),
            HybridMCPSystem(GroundedTemplateLLM()),
        ]
    elif backend == "openai":
        llm = OpenAICompatibleClient.from_env(min_interval_s=delay_s)
        systems = [
            NaivePromptSystem(llm),
            RAGOnlySystem(llm),
            HybridMCPSystem(llm),
        ]
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    return [evaluate_system(sys, cases, verbose=verbose) for sys in systems]


def main() -> None:
    p = argparse.ArgumentParser(prog="eval-runner")
    p.add_argument("--split", choices=["dev", "heldout"], default="heldout")
    p.add_argument("--backend", choices=["offline", "openai"], default="offline")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--per-mode", type=int, default=None, help="Take N cases from each failure mode (stratified slice)")
    p.add_argument("--delay", type=float, default=0.0, help="Min seconds between live LLM calls (free-tier RPM pacing)")
    p.add_argument("--verbose", action="store_true", help="Print per-case progress during live evals")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    results = run_benchmark(
        split=args.split,
        backend=args.backend,
        limit=args.limit,
        per_mode=args.per_mode,
        delay_s=args.delay,
        verbose=args.verbose or (args.backend == "openai"),
    )
    print(f"\nEVALUATION REPORT ({args.split} split, backend={args.backend}, n={results[0].total_cases})\n")
    print(render_markdown_table(results))
    print("\nPER-FAILURE-MODE ACCURACY (Hybrid MCP+Guardrail):")
    for mode, acc in results[-1].by_failure_mode.items():
        print(f"  {mode:<32} {acc * 100:.1f}%")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
