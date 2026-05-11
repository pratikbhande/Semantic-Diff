import os
from jinja2 import Environment, FileSystemLoader
import json
from datetime import datetime

def generate_html_report(report, path: str):
    template_dir = os.path.join(os.path.dirname(__file__), "templates")
    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template("report.html.jinja2")
    
    # Prepare data for Chart.js
    labels = [d.dimension for d in report.dimension_scores]
    base_data = [d.base_score for d in report.dimension_scores]
    tuned_data = [d.finetuned_score for d in report.dimension_scores]
    
    html = template.render(
        report=report,
        labels_json=json.dumps(labels),
        base_data_json=json.dumps(base_data),
        tuned_data_json=json.dumps(tuned_data)
    )
    
    with open(path, "w") as f:
        f.write(html)
