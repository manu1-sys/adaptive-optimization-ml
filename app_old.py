
import os
import math
import joblib
import pandas as pd
import plotly.express as px
import gradio as gr
from pyscipopt import Model

# =====================================================
# 1. LOAD PROJECT FILES
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def project_file(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required project file missing: {filename}")
    return path

MODEL_PATH = project_file("random_forest_model_7_features.pkl")

rf_model = joblib.load(MODEL_PATH)

FEATURES = [
    "variables",
    "constraints",
    "binary_variables",
    "integer_variables",
    "continuous_variables",
    "file_size_kb",
    "sparsity"
]

if list(rf_model.feature_names_in_) != FEATURES:
    raise ValueError(
        "The model's feature names or order do not match the application."
    )

results = pd.read_csv(project_file("expanded_scip_results.csv"))
fixed_results = pd.read_csv(project_file("independent_fixed_results.csv"))
adaptive_results = pd.read_csv(project_file("independent_adaptive_results.csv"))

# =====================================================
# 2. SOLVER CONFIGURATIONS
# =====================================================

CONFIGURATIONS = {
    "default": {},
    "no_presolve": {"presolving/maxrounds": 0},
    "no_separation": {"separating/maxrounds": 0}
}

# =====================================================
# 3. SEVEN-FEATURE EXTRACTION
# =====================================================

def extract_problem_features(file_path):
    model = Model()
    model.hideOutput()

    try:
        model.readProblem(file_path)

        variables = model.getVars()
        constraints = model.getConss()

        nonzero = 0

        for cons in constraints:
            coefficients = model.getValsLinear(cons)
            nonzero += sum(
                abs(value) > 1e-12
                for value in coefficients.values()
            )

        total = len(variables) * len(constraints)
        sparsity = 1 - (nonzero / total) if total > 0 else 0

        feature_values = {
            "variables": len(variables),
            "constraints": len(constraints),
            "binary_variables": sum(
                v.vtype() == "BINARY" for v in variables
            ),
            "integer_variables": sum(
                v.vtype() == "INTEGER" for v in variables
            ),
            "continuous_variables": sum(
                v.vtype() == "CONTINUOUS" for v in variables
            ),
            "file_size_kb": os.path.getsize(file_path) / 1024,
            "sparsity": sparsity
        }

        return feature_values

    finally:
        model.free()

# =====================================================
# 4. ADAPTIVE SCIP OPTIMIZATION
# =====================================================

def adaptive_solve(file_path, time_limit=5):

    feature_values = extract_problem_features(file_path)

    input_data = pd.DataFrame(
        [feature_values],
        columns=FEATURES
    )

    predicted_config = rf_model.predict(input_data)[0]

    if predicted_config not in CONFIGURATIONS:
        raise ValueError(
            f"Unknown predicted configuration: {predicted_config}"
        )

    solver = Model()
    solver.hideOutput()

    try:
        solver.readProblem(file_path)
        solver.setParam("limits/time", float(time_limit))

        for parameter, value in CONFIGURATIONS[predicted_config].items():
            solver.setParam(parameter, value)

        solver.optimize()

        primal = solver.getPrimalbound()
        gap = solver.getGap()

        if not math.isfinite(primal) or abs(primal) >= 1e19:
            primal = None

        if not math.isfinite(gap) or abs(gap) >= 1e19:
            gap = None

        return {
            "features": feature_values,
            "predicted_configuration": predicted_config,
            "status": str(solver.getStatus()),
            "runtime_seconds": solver.getSolvingTime(),
            "primal_bound": primal,
            "gap": gap,
            "solutions_found": solver.getNSols()
        }

    finally:
        solver.free()

# =====================================================
# 5. OPTIMIZATION REPORT
# =====================================================

def run_optimization(file_path):

    if file_path is None:
        return "Please upload an MPS or MPS.GZ file."

    try:
        result = adaptive_solve(file_path, time_limit=5)

        features_text = "\n".join(
            [
                f"- **{key}:** {value:.6f}"
                if isinstance(value, float)
                else f"- **{key}:** {value}"
                for key, value in result["features"].items()
            ]
        )

        primal = (
            result["primal_bound"]
            if result["primal_bound"] is not None
            else "Not available"
        )

        gap = (
            result["gap"]
            if result["gap"] is not None
            else "Not available"
        )

        report = f"""
# Optimization Results

### Input
**File:** {os.path.basename(file_path)}

### Extracted Problem Features
{features_text}

### Machine Learning Prediction
**Selected Strategy:** `{result['predicted_configuration']}`

### SCIP Solver Results

| Metric | Result |
|---|---|
| Solver Status | {result['status']} |
| Runtime | {result['runtime_seconds']:.4f} seconds |
| Primal Bound | {primal} |
| Optimality Gap | {gap} |
| Feasible Solutions Found | {result['solutions_found']} |

---

**Process:** File → Feature Extraction → Random Forest Prediction → SCIP Optimization
"""
        return report

    except Exception as e:
        return f"**Error during optimization:** {str(e)}"

# =====================================================
# 6. ORIGINAL PERFORMANCE CHARTS
# =====================================================

status_data = (
    results.groupby(["configuration", "status"])
    .size()
    .reset_index(name="count")
)

fig_status = px.bar(
    status_data,
    x="configuration",
    y="count",
    color="status",
    barmode="group",
    title="Solver Status Comparison",
    labels={
        "configuration": "Solver Configuration",
        "count": "Number of Instances",
        "status": "Solver Status"
    },
    color_discrete_sequence=["#ef4444", "#22c55e", "#3b82f6"]
)

solutions_data = (
    results.groupby("configuration", as_index=False)["solutions"]
    .mean()
)

fig_solutions = px.bar(
    solutions_data,
    x="configuration",
    y="solutions",
    title="Average Feasible Solutions Found",
    labels={
        "configuration": "Solver Configuration",
        "solutions": "Average Solutions"
    },
    color="configuration"
)

runtime_data = (
    results.groupby("configuration", as_index=False)["runtime"]
    .mean()
)

fig_runtime = px.bar(
    runtime_data,
    x="configuration",
    y="runtime",
    title="Average Solver Runtime",
    labels={
        "configuration": "Solver Configuration",
        "runtime": "Runtime (seconds)"
    },
    color="configuration"
)

# =====================================================
# 7. RETROSPECTIVE ADAPTIVE COMPARISON
# =====================================================

comparison_data = pd.DataFrame({
    "Comparison": [
        "Adaptive vs No Presolve",
        "Adaptive vs No Separation",
        "Adaptive vs Default"
    ],
    "Better": [8, 5, 11],
    "Equal": [14, 12, 6],
    "Worse": [1, 3, 3]
})

comparison_long = comparison_data.melt(
    id_vars="Comparison",
    var_name="Outcome",
    value_name="Instances"
)

fig_adaptive = px.bar(
    comparison_long,
    x="Comparison",
    y="Instances",
    color="Outcome",
    barmode="group",
    title="Retrospective Adaptive vs Fixed Configuration Comparison",
    color_discrete_map={
        "Better": "#16a34a",
        "Equal": "#64748b",
        "Worse": "#dc2626"
    }
)

# =====================================================
# 8. INDEPENDENT EVALUATION CHARTS
# =====================================================

timeout_data = []

for config in ["default", "no_presolve", "no_separation"]:
    subset = fixed_results[
        fixed_results["configuration"] == config
    ]

    timeout_data.append({
        "Configuration": config,
        "Timeout Rate (%)":
            (subset["status"] == "timelimit").mean() * 100
    })

timeout_data.append({
    "Configuration": "adaptive",
    "Timeout Rate (%)":
        (adaptive_results["status"] == "timelimit").mean() * 100
})

independent_timeout_df = pd.DataFrame(timeout_data)

fig_independent_timeout = px.bar(
    independent_timeout_df,
    x="Configuration",
    y="Timeout Rate (%)",
    title="Independent Test: Timeout Rate Comparison",
    text="Timeout Rate (%)"
)
fig_independent_timeout.update_layout(yaxis_range=[0, 100])

independent_runtime_data = []

for config in ["default", "no_presolve", "no_separation"]:
    subset = fixed_results[
        fixed_results["configuration"] == config
    ]

    independent_runtime_data.append({
        "Configuration": config,
        "Average Runtime (seconds)": subset["runtime"].mean()
    })

independent_runtime_data.append({
    "Configuration": "adaptive",
    "Average Runtime (seconds)": adaptive_results["runtime"].mean()
})

independent_runtime_df = pd.DataFrame(independent_runtime_data)

fig_independent_runtime = px.bar(
    independent_runtime_df,
    x="Configuration",
    y="Average Runtime (seconds)",
    title="Independent Test: Average Solver Runtime",
    text_auto=".2f"
)

overhead_df = pd.DataFrame({
    "Execution Stage": [
        "Solver execution",
        "Total end-to-end execution"
    ],
    "Average Time (seconds)": [
        adaptive_results["runtime"].mean(),
        adaptive_results["total_wall_time"].mean()
    ]
})

fig_independent_overhead = px.bar(
    overhead_df,
    x="Execution Stage",
    y="Average Time (seconds)",
    title="Adaptive Solver: End-to-End Execution Time",
    text_auto=".2f"
)

# =====================================================
# 9. DASHBOARD STYLING
# =====================================================

home_css = """
.main-title {
    text-align: center;
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(120deg, #172554, #2563eb);
    color: white;
    margin-bottom: 20px;
}
.main-title h1 {
    color: white !important;
    font-size: 32px;
}
.main-title p {
    color: #dbeafe !important;
}
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin: 20px 0;
}
.stat-card {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 13px;
    padding: 20px;
    text-align: center;
}
.stat-card h2 {
    color: #2563eb !important;
    font-size: 27px;
    margin: 5px;
}
.stat-card p {
    color: #475569 !important;
    margin: 4px;
}
.workflow {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 10px;
    margin: 20px 0;
}
.workflow-step {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 12px;
    padding: 17px 12px;
    text-align: center;
    color: #1e3a8a !important;
    font-weight: bold;
    min-width: 125px;
}
.workflow-arrow {
    color: #2563eb !important;
    font-size: 22px;
    font-weight: bold;
}
.feature-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
}
.feature-item {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 12px;
    border-radius: 9px;
    color: #1e293b !important;
}
@media(max-width: 650px) {
    .stat-grid { grid-template-columns: repeat(2, 1fr); }
    .feature-grid { grid-template-columns: 1fr; }
}
"""

# =====================================================
# 10. COMPLETE FIVE-TAB DASHBOARD
# =====================================================

with gr.Blocks(
    title="Adaptive Optimization",
    css=home_css,
    theme=gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate"
    )
) as demo:

    gr.HTML("""
    <div class="main-title">
        <h1>⚡ ADAPTIVE OPTIMIZATION</h1>
        <p>AI & ML Based Mathematical Optimization Platform</p>
        <p>Intelligent MILP Solver Configuration using Machine Learning</p>
    </div>
    """)

    with gr.Tabs():

        # HOME
        with gr.Tab("🏠 Home"):

            gr.Markdown("## Welcome to Adaptive Optimization")

            gr.Markdown(
                "An intelligent platform that uses Machine Learning "
                "to select a suitable solver configuration for MILP problems."
            )

            gr.HTML("""
            <div class="stat-grid">
                <div class="stat-card">
                    <h2>7</h2>
                    <p>Problem Features</p>
                </div>
                <div class="stat-card">
                    <h2>3</h2>
                    <p>Solver Configurations</p>
                </div>
                <div class="stat-card">
                    <h2>90</h2>
                    <p>Benchmark Runs</p>
                </div>
                <div class="stat-card">
                    <h2>30</h2>
                    <p>MIPLIB Instances</p>
                </div>
            </div>

            <h2>System Architecture</h2>
            <div class="workflow">
                <div class="workflow-step">📁<br>Upload MILP</div>
                <div class="workflow-arrow">➜</div>
                <div class="workflow-step">🔍<br>Feature Extraction</div>
                <div class="workflow-arrow">➜</div>
                <div class="workflow-step">🤖<br>Random Forest</div>
                <div class="workflow-arrow">➜</div>
                <div class="workflow-step">⚙️<br>SCIP Solver</div>
                <div class="workflow-arrow">➜</div>
                <div class="workflow-step">📊<br>Results</div>
            </div>

            <h2>Seven Extracted Problem Features</h2>
            <div class="feature-grid">
                <div class="feature-item">1. Number of Variables</div>
                <div class="feature-item">2. Number of Constraints</div>
                <div class="feature-item">3. Binary Variables</div>
                <div class="feature-item">4. Integer Variables</div>
                <div class="feature-item">5. Continuous Variables</div>
                <div class="feature-item">6. File Size (KB)</div>
                <div class="feature-item">7. Matrix Sparsity</div>
            </div>
            """)

            gr.Markdown("""
            ### Our Objective

            Select a suitable SCIP solver configuration based on
            mathematical problem characteristics using a trained
            Random Forest classification model.
            """)

        # OPTIMIZE
        with gr.Tab("⚙️ Optimize"):

            gr.Markdown("## Run Adaptive Optimization")
            gr.Markdown("Upload your MPS or compressed MPS problem file.")

            file_input = gr.File(
                label="Upload MILP Problem",
                file_types=[".mps", ".gz"],
                type="filepath"
            )

            run_button = gr.Button(
                "▶ Run Adaptive Optimization",
                variant="primary"
            )

            output = gr.Markdown()

            run_button.click(
                fn=run_optimization,
                inputs=file_input,
                outputs=output
            )

        # ORIGINAL PERFORMANCE
        with gr.Tab("📊 Performance"):

            gr.Markdown("## Benchmark Performance Analysis")

            gr.Markdown("""
            **Benchmark dataset:** 30 MIPLIB instances

            **Solver configurations:** Default, No Presolve, No Separation

            **Time limit:** 5 seconds per solver run

            **Total experiments:** 90 SCIP runs
            """)

            gr.Markdown("### 1. Solver Status Comparison")
            gr.Plot(value=fig_status)

            gr.Markdown("### 2. Average Feasible Solutions")
            gr.Plot(value=fig_solutions)

            gr.Markdown("### 3. Average Solver Runtime")
            gr.Plot(value=fig_runtime)

            gr.Markdown("### 4. Adaptive vs Fixed Configuration")
            gr.Plot(value=fig_adaptive)

            gr.Markdown("""
            ### Experimental Observations

            - All three fixed configurations produced identical
              status counts: 1 optimal, 1 infeasible and 28 timeouts.
            - Default produced the highest average number of
              feasible solutions.
            - No Separation had the lowest average runtime by a
              very small margin.

            ### Adaptive Strategy Evaluation

            This retrospective comparison uses previously recorded
            benchmark outcomes. It is not an independent end-to-end
            adaptive benchmark.
            """)

        # INDEPENDENT EVALUATION
        with gr.Tab("📈 Independent Evaluation"):

            gr.Markdown("## Independent Test Evaluation")

            gr.Markdown("""
            Evaluation using 10 independent test instances.

            **Fixed configuration runs:** 30

            **Adaptive runs:** 10

            **Adaptive average solver runtime:** 6.143 seconds

            **Adaptive average end-to-end time:** 7.388 seconds

            **Average additional processing overhead:** 1.245 seconds
            """)

            gr.Markdown("### 1. Timeout Rate Comparison")
            gr.Plot(value=fig_independent_timeout)

            gr.Markdown("### 2. Average Solver Runtime")
            gr.Plot(value=fig_independent_runtime)

            gr.Markdown("### 3. Adaptive End-to-End Execution Time")
            gr.Plot(value=fig_independent_overhead)

            gr.Markdown("""
            ### Evaluation Notes

            All 10 adaptive runs reached the time limit.

            The results are preliminary and do not establish
            that adaptive selection consistently outperforms
            fixed configurations.
            """)

        # ABOUT
        with gr.Tab("ℹ️ About"):

            gr.Markdown("""
            ## About the Project

            **Project Title:**

            Adaptive Strategy Selection for Mathematical Optimization

            ### Technologies Used

            - Python
            - Random Forest Classifier
            - Scikit-learn
            - PySCIPOpt / SCIP
            - Pandas
            - NumPy
            - Plotly
            - Gradio

            ### Department

            Artificial Intelligence and Machine Learning

            ### Project Objective

            To develop a machine-learning-based approach that
            predicts suitable solver configurations for
            mathematical optimization problems.
            """)

# =====================================================
# 11. START SERVER
# =====================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True
    )
