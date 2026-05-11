from rich.console import Console
from rich.table import Table
from rich.panel import Panel

def print_terminal_report(report):
    console = Console()
    
    console.print(Panel.fit(f"""[bold]SEMANTIC DIFF REPORT[/bold]
base:      {report.base_model_id}
finetuned: {report.finetuned_model_id}
generated: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}  |  {report.total_probes_run} probes  |  {report.total_runtime_seconds:.0f}s""", border_style="blue"))
    
    net_str = f"NET ASSESSMENT: {report.net_assessment.upper()}"
    if report.overall_score_delta > 0:
        net_str = f"[green]{net_str}  (+{report.overall_score_delta*100:.1f}% avg capability)[/green]"
    else:
        net_str = f"[red]{net_str}  ({report.overall_score_delta*100:.1f}% avg capability)[/red]"
    console.print(Panel.fit(net_str))

    table = Table(title="CAPABILITY CHANGES")
    table.add_column("Dimension")
    table.add_column("Base")
    table.add_column("Tuned")
    table.add_column("Delta")
    table.add_column("Signif.")

    for dim in report.dimension_scores:
        signif_str = f"● {dim.significance.upper()}" if dim.significance in ["major", "significant"] else f"○ {dim.significance}"
        delta_str = f"[green]+{dim.delta:.3f}[/green]" if dim.delta > 0 else f"[red]{dim.delta:.3f}[/red]"
        table.add_row(
            dim.dimension,
            f"{dim.base_score:.3f}",
            f"{dim.finetuned_score:.3f}",
            delta_str,
            signif_str
        )
    console.print(table)
    
    console.print("\n[bold]TOP GAINS[/bold]")
    for dim, delta in report.top_gains:
        console.print(f"▲ {dim}: [green]+{delta:.3f}[/green]")
        
    console.print("\n[bold]TOP LOSSES[/bold]")
    for dim, delta in report.top_losses:
        console.print(f"▼ {dim}: [red]{delta:.3f}[/red]")
        
    if report.weight_deltas:
        console.print("\n[bold]WEIGHT ANALYSIS (top 5 most changed layers)[/bold]")
        for w in report.weight_deltas[:5]:
            console.print(f"  {w.layer_name}  L2Δ={w.l2_norm_delta:.3f}  cos_sim={w.cosine_similarity:.3f}")
