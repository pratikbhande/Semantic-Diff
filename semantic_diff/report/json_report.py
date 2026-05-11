import json

def generate_json_report(report, path: str):
    data = report.to_dict()
    # Need to handle datetime serialization
    def default_serializer(obj):
        from datetime import datetime
        if isinstance(obj, datetime):
            return obj.isoformat()
        raise TypeError(f"Type {type(obj)} not serializable")
        
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=default_serializer)
