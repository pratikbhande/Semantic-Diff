import gradio as gr
import pandas as pd
from semantic_diff import compare
from semantic_diff.core.probe_bank import PROBES
from semantic_diff.core.cache import ResultCache
from semantic_diff.plugins.registry import registry

def get_all_dimensions():
    dims = set(p.dimension for p in PROBES)
    registry.discover()
    for d in registry.list():
        dims.add(d)
    return sorted(list(dims))

def run_compare(base, finetuned, dims, quick):
    if not base or not finetuned:
        return "Error: Please provide base and finetuned model IDs.", None
        
    try:
        report = compare(
            base=base,
            finetuned=finetuned,
            dimensions=dims if dims else "all",
            quick=quick,
            device="cpu", # Force CPU for safety
            mock=(base == "mock")
        )
        
        md = f"## Net Assessment: {report.net_assessment.upper()} ({report.overall_score_delta*100:+.1f}%)\\n\\n"
        
        data = []
        for d in report.dimension_scores:
            data.append({
                "Dimension": d.dimension,
                "Base": d.base_score,
                "Tuned": d.finetuned_score,
                "Delta": d.delta,
                "Significance": d.significance
            })
            
        df = pd.DataFrame(data)
        
        return md, df
    except Exception as e:
        return f"Error: {str(e)}", None

def get_probes_for_dim(dim):
    probes = [p for p in PROBES if p.dimension == dim]
    data = [{"ID": p.id, "Prompt": p.prompt, "Score Method": p.score_method} for p in probes]
    return pd.DataFrame(data)

def get_cache_stats():
    c = ResultCache()
    stats = c.stats()
    return f"Entries: {stats['entries']}\\nSize (bytes): {stats['size_bytes']}\\nHits: {stats['hits']}\\nMisses: {stats['misses']}"

def clear_cache():
    c = ResultCache()
    c.clear()
    return get_cache_stats()

with gr.Blocks(title="Semantic Diff") as app:
    gr.Markdown("# Semantic Diff")
    
    with gr.Tabs():
        with gr.Tab("Compare Models"):
            with gr.Row():
                base_input = gr.Textbox(label="Base Model ID / Path", value="mock")
                tuned_input = gr.Textbox(label="Fine-tuned Model ID / Path", value="mock")
                
            dims_input = gr.CheckboxGroup(choices=get_all_dimensions(), label="Dimensions (leave empty for all)")
            quick_input = gr.Checkbox(label="Quick Mode (5 probes/dim)")
            
            run_btn = gr.Button("RUN DIFF", variant="primary")
            
            out_md = gr.Markdown()
            out_table = gr.Dataframe()
            
            run_btn.click(run_compare, inputs=[base_input, tuned_input, dims_input, quick_input], outputs=[out_md, out_table])
            
        with gr.Tab("Probe Explorer"):
            dim_select = gr.Dropdown(choices=get_all_dimensions(), label="Select Dimension")
            probe_table = gr.Dataframe()
            dim_select.change(get_probes_for_dim, inputs=[dim_select], outputs=[probe_table])
            
        with gr.Tab("ThoughtPrint Evaluator"):
            gr.Markdown("Special mode for evaluating ThoughtPrint capability transfer.")
            tp_base = gr.Textbox(label="Base Model", value="unsloth/gemma-2-2b-instruct-bnb-4bit", interactive=False)
            tp_tuned = gr.Textbox(label="ThoughtPrint Adapter Path")
            tp_btn = gr.Button("Evaluate ThoughtPrint")
            tp_out_md = gr.Markdown()
            tp_out_table = gr.Dataframe()
            
            def run_tp(tuned):
                return run_compare(tp_base.value, tuned, ["reasoning_depth", "instruction_following", "mathematical_reasoning"], False)
                
            tp_btn.click(run_tp, inputs=[tp_tuned], outputs=[tp_out_md, tp_out_table])
            
        with gr.Tab("Cache & Settings"):
            stats_text = gr.Text(label="Cache Stats", value=get_cache_stats())
            refresh_btn = gr.Button("Refresh Stats")
            clear_btn = gr.Button("Clear Cache")
            
            refresh_btn.click(get_cache_stats, outputs=[stats_text])
            clear_btn.click(clear_cache, outputs=[stats_text])

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
