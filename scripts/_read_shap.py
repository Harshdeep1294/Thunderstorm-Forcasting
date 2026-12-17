import json, pathlib, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

root = pathlib.Path("reports/shap")

for name in ["xgboost", "random_forest", "logistic_regression", "svm_linear"]:
    d = json.loads((root / f"global_importance_{name}.json").read_text(encoding="utf-8"))
    print(f"=== {name} TOP 15 ===")
    for item in d["mean_abs_shap_ranking"][:15]:
        print(f"  {item['rank']:2d}. {item['feature']:<42} {item['mean_abs_shap']:.6f}")
    print()

print("\n\n=== EXAMPLES ===\n")
for name in ["xgboost", "random_forest", "logistic_regression", "svm_linear"]:
    d = json.loads((root / f"examples_{name}.json").read_text(encoding="utf-8"))
    print(f"--- {name} ---")
    for ex in d["examples"]:
        print(f"  [{ex['example_type']}] ts={ex['timestamp']} true={ex['true_label']} pred={ex['predicted_label']} prob={ex['predicted_prob']} thr={ex['threshold_used']}")
        for c in ex["top8_shap_contributions"][:5]:
            print(f"    {c['feature']:<42} shap={c['shap_value']:+.5f}  val={c['feature_value']}")
    print()
