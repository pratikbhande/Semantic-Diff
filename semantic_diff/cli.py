import json
import click
from semantic_diff import compare as compare_api, compare_v2, score as score_api, load_report
from semantic_diff.plugins.registry import registry
from semantic_diff.core.cache import ResultCache

@click.group()
def cli():
    """Semantic Diff - git diff for language models"""
    pass

@cli.command()
@click.option('--base', required=True, help='Base model ID or path')
@click.option('--finetuned', required=True, help='Finetuned model ID or path')
@click.option('--dimensions', default='all', help='Comma-separated dimensions or "all"')
@click.option('--output', default='report.html', help='Output file path')
@click.option('--format', default='html', type=click.Choice(['html', 'json', 'markdown', 'terminal']), help='Output format')
@click.option('--quick/--no-quick', default=False, help='Run 5 probes per dim instead of 20')
@click.option('--cache/--no-cache', 'use_cache', default=True, help='Use cached results')
@click.option('--weights/--no-weights', default=True, help='Run weight analysis')
@click.option('--device', default='cpu', help='Device to use (cpu, cuda)')
@click.option('--mock', is_flag=True, help='Use mock models for testing pipeline')
def compare(base, finetuned, dimensions, output, format, quick, use_cache, weights, device, mock):
    """Compare a base model with a finetuned model."""
    if mock:
        base = "mock"
        finetuned = "mock"
        
    dims = dimensions if dimensions == 'all' else dimensions.split(',')
    
    report = compare_api(
        base=base,
        finetuned=finetuned,
        dimensions=dims,
        quick=quick,
        device=device,
        use_cache=use_cache,
        use_weights=weights
    )
    
    if format == 'html':
        report.save_html(output)
        click.echo(f"Report saved to {output}")
    elif format == 'json':
        report.save_json(output)
        click.echo(f"Report saved to {output}")
    elif format == 'markdown':
        report.save_markdown(output)
        click.echo(f"Report saved to {output}")
    elif format == 'terminal':
        report.print_terminal()

@cli.command()
@click.option('--model', required=True, help='Model ID or path')
@click.option('--dimension', required=True, help='Dimension to score')
@click.option('--format', default='terminal', help='Output format')
@click.option('--device', default='cpu', help='Device to use (cpu, cuda)')
def score(model, dimension, format, device):
    """Score a single model on a dimension."""
    results = score_api(model, dimension, device=device)
    for r in results:
        click.echo(f"{r.probe_id}: {r.score}")

@cli.command()
def list_dimensions():
    """List all available dimensions."""
    from semantic_diff.core.probe_bank import PROBES
    dims = set(p.dimension for p in PROBES)
    registry.discover()
    for d in registry.list():
        dims.add(d)
    for d in sorted(dims):
        click.echo(d)

@cli.command()
@click.option('--dimension', required=True)
def list_probes(dimension):
    """Show all probes for a dimension."""
    from semantic_diff.core.probe_bank import PROBES
    probes = [p for p in PROBES if p.dimension == dimension]
    for p in probes:
        click.echo(f"{p.id}: {p.prompt}")

@cli.group(name="cache")
def cache_group():
    """Manage cache."""
    pass

@cache_group.command(name="stats")
def cache_stats():
    """Show cache stats."""
    c = ResultCache()
    for k, v in c.stats().items():
        click.echo(f"{k}: {v}")

@cache_group.command(name="clear")
@click.option('--model', default=None, help='Clear only for this model')
def cache_clear(model):
    """Wipe cached results."""
    c = ResultCache()
    c.clear(model)
    click.echo("Cache cleared.")

@cli.command(name="analyze")
@click.option('--base', required=True, help='Base model ID or path')
@click.option('--finetuned', required=True, help='Finetuned model ID or path')
@click.option('--tier', default='standard', type=click.Choice(['quick', 'standard', 'deep']), help='Analysis depth tier')
@click.option('--dimensions', default='all', help='Comma-separated dimensions or "all"')
@click.option('--output', default=None, help='Output file path (json)')
@click.option('--format', 'fmt', default='terminal', type=click.Choice(['terminal', 'json']), help='Output format')
@click.option('--device', default='cpu', help='Device (cpu, cuda)')
@click.option('--adapter-path', default=None, help='Path to LoRA adapter directory')
@click.option('--skip', default=None, help='Comma-separated analyzers to skip')
@click.option('--ci', is_flag=True, help='CI mode: exit code 1 if gates fail')
@click.option('--mock', is_flag=True, help='Use mock models for testing')
def analyze(base, finetuned, tier, dimensions, output, fmt, device, adapter_path, skip, ci, mock):
    """V2 analysis: tiered analyzers + insights + CI gates."""
    if mock:
        base = "mock"
        finetuned = "mock"

    dims = dimensions if dimensions == 'all' else dimensions.split(',')
    skip_list = skip.split(',') if skip else None

    report = compare_v2(
        base=base, finetuned=finetuned, tier=tier,
        dimensions=dims, device=device,
        adapter_path=adapter_path, skip_analyzers=skip_list,
    )

    if fmt == 'terminal':
        click.echo(report.summary)
        click.echo()
        if report.insights:
            click.echo("INSIGHTS:")
            for i, ins in enumerate(report.insights, 1):
                icon = {"critical": "!!", "notable": "!", "informational": "-"}.get(ins.severity, "-")
                click.echo(f"  [{icon}] {ins.claim} (confidence: {ins.confidence:.0%})")
                click.echo(f"      Action: {ins.actionability}")
        click.echo()
        gate_str = "PASS" if report.gates.overall_pass else "FAIL"
        click.echo(f"CI GATES: {gate_str} (safety={report.gates.safety_pass}, capability={report.gates.capability_pass}, regression={report.gates.regression_pass})")
    elif fmt == 'json':
        out_path = output or "analysis.json"
        report.save_json(out_path)
        click.echo(f"Analysis saved to {out_path}")

    if ci and not report.gates.overall_pass:
        raise SystemExit(1)


@cli.command(name="insights")
@click.argument('report_path')
def show_insights(report_path):
    """Show insights from a saved analysis JSON."""
    with open(report_path) as f:
        data = json.load(f)
    insights = data.get("insights", [])
    if not insights:
        click.echo("No insights found.")
        return
    for ins in insights:
        sev = ins.get("severity", "?")
        click.echo(f"[{sev}] {ins.get('claim', '')} (confidence: {ins.get('confidence', 0):.0%})")
        click.echo(f"  Action: {ins.get('actionability', '')}")


@cli.group(name="plugins")
def plugins_group():
    """Manage plugins."""
    pass

@plugins_group.command(name='list')
def list_plugins():
    """Show registered plugins."""
    registry.discover()
    for name, p in registry.list().items():
        click.echo(f"{name}: {p.display_name}")

if __name__ == '__main__':
    cli()
