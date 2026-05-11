from click.testing import CliRunner
from semantic_diff.cli import cli


def test_analyze_mock_terminal():
    runner = CliRunner()
    result = runner.invoke(cli, ["analyze", "--base", "mock", "--finetuned", "mock", "--mock", "--tier", "quick"])
    assert result.exit_code == 0
    assert "SEMANTIC DIFF" in result.output
    assert "CI GATES" in result.output


def test_analyze_ci_pass():
    runner = CliRunner()
    result = runner.invoke(cli, ["analyze", "--mock", "--base", "x", "--finetuned", "x", "--tier", "quick", "--ci"])
    assert result.exit_code == 0


def test_analyze_skip():
    runner = CliRunner()
    result = runner.invoke(cli, ["analyze", "--mock", "--base", "x", "--finetuned", "x", "--tier", "quick", "--skip", "logit_divergence"])
    assert result.exit_code == 0
