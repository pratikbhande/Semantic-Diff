def generate_markdown_report(report, path: str):
    md = f"""# Semantic Diff Report

**Base:** `{report.base_model_id}`  
**Finetuned:** `{report.finetuned_model_id}`  
**Net Assessment:** {report.net_assessment.upper()} ({report.overall_score_delta*100:+.1f}%)

## Capability Changes

| Dimension | Base | Tuned | Delta | Significance |
|-----------|------|-------|-------|--------------|
"""
    for dim in report.dimension_scores:
        icon = "✅" if dim.direction == "gained" else "❌" if dim.direction == "lost" else "➖"
        md += f"| {dim.dimension} | {dim.base_score:.3f} | {dim.finetuned_score:.3f} | {dim.delta:+.3f} | {icon} {dim.significance} |\n"
        
    if report.weight_deltas:
        md += "\n## Most Changed Layers\n\n"
        for w in report.weight_deltas[:5]:
            md += f"- `{w.layer_name}` (L2Δ: {w.l2_norm_delta:.3f}, cos_sim: {w.cosine_similarity:.3f})\n"
            
    with open(path, "w") as f:
        f.write(md)
