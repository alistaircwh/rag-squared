"""One-shot: run an eval suite end-to-end."""

import sys

from research_rag.evaluation.runner import run_suite

if __name__ == "__main__":
    suite = sys.argv[1] if len(sys.argv) > 1 else "default"
    run_id = run_suite(suite)
    print(f"run_id: {run_id}")
