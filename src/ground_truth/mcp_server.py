"""Python MCP server exposing exactly the three ground-truth tools.

Run: ``python -m ground_truth.mcp_server`` (FastMCP over stdio).
Implementations live in ``ground_truth.tools`` and are wrapped here
unchanged, so the MCP surface can never drift from the pipeline.
"""

from __future__ import annotations

from fastmcp import FastMCP

from ground_truth import tools as _tools

mcp = FastMCP("ground-truth-agent")


@mcp.tool()
def build_review_sample(sample_size: int = 60) -> list[dict]:
    """Build the stratified + uncertainty-directed human review queue."""
    return _tools.build_review_sample(sample_size)


@mcp.tool()
def run_quality_detectors() -> dict:
    """Run the five data-quality detectors and score them vs known truth."""
    return _tools.run_quality_detectors()


@mcp.tool()
def draft_quality_report() -> dict:
    """Draft the dataset quality report. Draft only, never publishes."""
    return _tools.draft_quality_report()


if __name__ == "__main__":
    mcp.run()
