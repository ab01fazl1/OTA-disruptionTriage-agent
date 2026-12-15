"""Unit tests for Phase 6: Docker, Compose, env template, and CI eval gate."""
from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Phase6PackagingTests(unittest.TestCase):
    def test_dockerfile_and_compose_define_full_stack(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("uvicorn", dockerfile)
        self.assertIn("src.api.app:create_fastapi_app", dockerfile)

        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("pgvector/pgvector:pg16", compose)
        self.assertIn("redis:7-alpine", compose)
        self.assertIn("schema.sql", compose)
        self.assertIn("condition: service_healthy", compose)

    def test_ci_workflow_enforces_eval_regression_gates(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("unittest discover -s tests", ci)
        self.assertIn("src.eval.runner --split heldout", ci)
        self.assertIn('hybrid["refund_math_exactness"] == 1.0', ci)
        self.assertIn('hybrid["action_accuracy"] >= 0.90', ci)
        self.assertIn('hybrid["hallucination_rate"] == 0.0', ci)

    def test_env_example_documents_required_variables(self) -> None:
        env = (ROOT / ".env.example").read_text(encoding="utf-8")
        for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "REDIS_URL", "LANGFUSE_PUBLIC_KEY"):
            self.assertIn(key, env)


if __name__ == "__main__":
    unittest.main()
