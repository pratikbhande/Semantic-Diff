from semantic_diff import compare

if __name__ == "__main__":
    report = compare(
        base="mock",
        finetuned="mock",
        dimensions=["reasoning_depth", "code_quality"],
        quick=True,
        device="cpu",
        use_cache=True
    )
    
    print("Top Gains:", report.top_gains)
    print("Top Losses:", report.top_losses)
    print("Net Assessment:", report.net_assessment)
    print("Overall Score Delta:", report.overall_score_delta)
    
    report.print_terminal()
    report.save_html("basic_report.html")
