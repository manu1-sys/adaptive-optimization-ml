import os
import re
import math
import tempfile
import json
import shutil
from datetime import datetime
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
# 4. ADAPTIVE SCIP OPTIMIZATION + SOLUTION EXTRACTION
# =====================================================



# =====================================================
# PERSISTENT OPTIMIZATION HISTORY
# =====================================================

HISTORY_DIR = os.environ.get("HISTORY_DIR", os.path.join(os.getcwd(), "Adaptive_Optimization_History"))
HISTORY_FILES_DIR = os.path.join(HISTORY_DIR, "problem_files")
HISTORY_LOG = os.path.join(HISTORY_DIR, "history.jsonl")

os.makedirs(HISTORY_FILES_DIR, exist_ok=True)

HISTORY_COLUMNS = [
    "Date and Time",
    "Problem File",
    "Predicted Configuration",
    "Solver Status",
    "Objective Value",
    "Runtime (seconds)"
]


def load_history_records():
    records = []

    if not os.path.exists(HISTORY_LOG):
        return records

    with open(HISTORY_LOG, "r", encoding="utf-8") as f:
        raw = f.read()

    # Support both old literal \n separators and proper line breaks.
    raw = raw.replace("\\n", "\n")

    decoder = json.JSONDecoder()
    position = 0

    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1

        if position >= len(raw):
            break

        try:
            record, next_position = decoder.raw_decode(raw, position)
            if isinstance(record, dict):
                records.append(record)
            position = next_position
        except json.JSONDecodeError as error:
            print("History read warning:", error)
            break

    return records

def history_dataframe():
    records = load_history_records()
    rows = [
        {
            "Date and Time": r.get("date_time"),
            "Problem File": r.get("original_file"),
            "Predicted Configuration": r.get("configuration"),
            "Solver Status": r.get("status"),
            "Objective Value": r.get("objective_value"),
            "Runtime (seconds)": r.get("runtime_seconds")
        }
        for r in reversed(records)
    ]
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)

def history_file_choices():
    return [
        r.get("stored_file")
        for r in reversed(load_history_records())
        if r.get("stored_file")
    ]


def save_history_entry(file_path, result):
    timestamp = datetime.now().astimezone()
    original_name = os.path.basename(file_path)
    stored_name = timestamp.strftime("%Y%m%d_%H%M%S_%f") + "_" + original_name
    stored_path = os.path.join(HISTORY_FILES_DIR, stored_name)

    shutil.copy2(file_path, stored_path)

    record = {
        "date_time": timestamp.isoformat(timespec="seconds"),
        "original_file": original_name,
        "stored_file": stored_name,
        "configuration": result.get("predicted_configuration"),
        "status": result.get("status"),
        "objective_value": result.get("objective_value"),
        "runtime_seconds": result.get("runtime_seconds")
    }

    with open(HISTORY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")

def refresh_history_view():
    choices = history_file_choices()
    selected = choices[0] if choices else None
    return (
        history_dataframe(),
        gr.update(choices=choices, value=selected)
    )

def download_history_file(selected_file):
    if not selected_file:
        return None

    safe_name = os.path.basename(selected_file)
    path = os.path.join(HISTORY_FILES_DIR, safe_name)

    return path if os.path.isfile(path) else None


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

        status = str(solver.getStatus())
        primal = solver.getPrimalbound()
        gap = solver.getGap()

        if not math.isfinite(primal) or abs(primal) >= 1e19:
            primal = None

        if not math.isfinite(gap) or abs(gap) >= 1e19:
            gap = None

        best_solution = solver.getBestSol()

        decision_variables = []
        objective_value = None
        objective_function = None
        objective_sense = "Not available"
        constraint_details = []

        if best_solution is not None:

            original_variables = solver.getVars(transformed=False)
            variables_by_name = {
                variable.name: variable
                for variable in original_variables
            }

            for variable in original_variables:
                value = solver.getSolVal(best_solution, variable)
                decision_variables.append({
                    "name": variable.name,
                    "value": float(value)
                })

            try:
                objective_value = float(
                    solver.getSolObjVal(best_solution)
                )
            except Exception:
                objective_value = None

            try:
                objective_function = str(solver.getObjective())
            except Exception:
                objective_function = "Objective expression unavailable"

            try:
                objective_sense = str(solver.getObjectiveSense())
            except Exception:
                objective_sense = "Not available"

            for constraint in solver.getConss(transformed=False):
                try:
                    coefficients = solver.getValsLinear(constraint)

                    activity = 0.0
                    for variable_name, coefficient in coefficients.items():
                        variable = variables_by_name.get(variable_name)
                        if variable is None:
                            continue

                        variable_value = solver.getSolVal(
                            best_solution, variable
                        )
                        activity += float(coefficient) * float(variable_value)

                    lhs = solver.getLhs(constraint)
                    rhs = solver.getRhs(constraint)

                    lhs_value = (
                        float(lhs)
                        if math.isfinite(lhs) and abs(lhs) < 1e19
                        else None
                    )
                    rhs_value = (
                        float(rhs)
                        if math.isfinite(rhs) and abs(rhs) < 1e19
                        else None
                    )

                    constraint_details.append({
                        "name": constraint.name,
                        "activity": float(activity),
                        "lower_bound": lhs_value,
                        "upper_bound": rhs_value
                    })

                except Exception:
                    # Some MPS constraints may not be ordinary linear rows.
                    # Skip unsupported rows rather than inventing values.
                    continue

        return {
            "features": feature_values,
            "predicted_configuration": predicted_config,
            "status": status,
            "runtime_seconds": solver.getSolvingTime(),
            "primal_bound": primal,
            "gap": gap,
            "solutions_found": solver.getNSols(),
            "has_solution": best_solution is not None,
            "decision_variables": decision_variables,
            "objective_function": objective_function,
            "objective_value": objective_value,
            "objective_sense": objective_sense,
            "constraints": constraint_details
        }

    finally:
        solver.free()


# =====================================================
# 5. ORIGINAL OPTIMIZATION REPORT
# =====================================================

def run_optimization(file_path):

    if file_path is None:
        return "Please upload an MPS or MPS.GZ file."

    try:
        result = adaptive_solve(file_path, time_limit=5)

        # Save this completed Optimize-tab run to Google Drive
        try:
            save_history_entry(file_path, result)
            print("Optimization history saved successfully.")
        except Exception as history_error:
            print(f"History saving error: {history_error}")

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
# ACTIONABLE INSIGHTS: RULE-BASED + OPTIONAL GENERATIVE AI
# =====================================================

def readable_objective(expression, sense):
    """Convert PySCIPOpt's common linear Expr string into readable algebra."""
    import re
    if not expression:
        return "Objective expression unavailable"
    text = str(expression)
    terms = re.findall(r"Term\((.*?)\):\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
    if not terms:
        return text
    pieces = []
    for name, coefficient_text in terms:
        coefficient = float(coefficient_text)
        sign = "-" if coefficient < 0 else "+"
        magnitude = abs(coefficient)
        number = f"{magnitude:g}"
        pieces.append((sign, f"{number}({name})"))
    expression_text = ""
    for index, (sign, term) in enumerate(pieces):
        if index == 0:
            expression_text += ("-" if sign == "-" else "") + term
        else:
            expression_text += f" {sign} {term}"
    direction = str(sense).lower()
    prefix = "Minimize" if "min" in direction else "Maximize" if "max" in direction else "Objective"
    return f"{prefix} Z = {expression_text}"


def objective_business_summary(result):
    """Explain a safe sign-reversed linear objective without assuming money/profit."""
    expression = result.get("objective_function") or ""
    sense = str(result.get("objective_sense") or "").lower()
    value = result.get("objective_value")
    terms = re.findall(
        r"Term\((.*?)\):\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        str(expression)
    )
    if not terms or value is None:
        return (
            "### Objective explained\n"
            f"- The solver reported **{value if value is not None else 'not available'}** "
            f"with direction **{result.get('objective_sense', 'not available')}**.\n"
            "- The objective could not be safely converted into a plain-language weighted score. "
            "Check the mathematical objective and its units."
        )

    coefficients = [(name, float(coef)) for name, coef in terms]
    # A minimization objective with only non-positive coefficients can be
    # multiplied by -1 to express the same choice as maximizing a weighted score.
    if "min" in sense and all(coef <= 0 for _, coef in coefficients):
        converted = [(name, -coef) for name, coef in coefficients]
        score = -float(value)
        formula = " + ".join(
            f"{coef:g} × {name}" for name, coef in converted
        )
        variable_values = {
            item["name"]: float(item["value"])
            for item in result.get("decision_variables", [])
        }
        contribution_lines = []
        for name, coef in converted:
            if name in variable_values:
                contribution_lines.append(
                    f"- **{name}:** {variable_values[name]:g} × {coef:g} = "
                    f"**{variable_values[name] * coef:g}** weighted units"
                )
        details = "\n".join(contribution_lines) if contribution_lines else (
            "Individual variable values were not available for contribution breakdown."
        )
        return (
            "### Business-friendly objective explanation\n"
            "The uploaded model is written as a minimization problem with non-positive "
            "objective coefficients. Multiplying the objective by −1 gives an equivalent "
            "weighted-score maximization view:\n\n"
            f"**Maximize weighted score = {formula}**\n\n"
            f"**Equivalent weighted score for this solution: {score:g} units**\n\n"
            f"{details}\n\n"
            "**Meaning:** This is a mathematical weighted score, not automatically money "
            "or profit. Treat it as profit only if the model owner confirms that the "
            "coefficients represent profit per unit and the score's units are monetary."
        )

    return (
        "### Objective explained\n"
        f"- **Mathematical direction:** {result.get('objective_sense', 'not available')}\n"
        f"- **Objective value:** {float(value):g}\n"
        "- The objective has not been converted into a business KPI because its "
        "coefficient signs/direction do not match the safe sign-reversal case. "
        "Confirm the objective's real-world meaning and units with the model owner."
    )


def build_rule_based_insights(result):
    """Create cautious, model-agnostic suggestions from reported solver values."""
    if not result.get("has_solution"):
        return "No actionable solution insights are available because SCIP did not return a feasible solution."

    lines = ["## Rule-Based Actionable Insights",
             "These findings are calculated from the uploaded model's variable values and supported linear-constraint bounds."]
    constraints = result.get("constraints", [])
    binding, slack_rows, violated = [], [], []
    tol = 1e-6

    for item in constraints:
        name = item["name"]
        activity = item["activity"]
        lhs, rhs = item["lower_bound"], item["upper_bound"]
        margins = []
        if lhs is not None:
            margins.append(("lower", activity - lhs))
        if rhs is not None:
            margins.append(("upper", rhs - activity))
        if not margins:
            continue
        nearest_side, nearest_margin = min(margins, key=lambda pair: abs(pair[1]))
        if nearest_margin < -tol:
            violated.append((name, nearest_side, nearest_margin))
        elif abs(nearest_margin) <= tol:
            binding.append((name, nearest_side))
        else:
            slack_rows.append((name, nearest_side, nearest_margin))

    if binding:
        lines.append("### Limits currently reached")
        for name, side in binding:
            lines.append(f"- **{name}** is at its {side}-side bound. If this limit represents a controllable capacity, test a carefully chosen change and solve again to measure its effect.")
    else:
        lines.append("- No supported linear constraint is exactly at a reported finite bound within the numerical tolerance.")

    if slack_rows:
        lines.append("### Remaining room in constraints")
        for name, side, margin in sorted(slack_rows, key=lambda x: x[2])[:8]:
            lines.append(f"- **{name}** has approximately {margin:.6g} units of distance to its nearest {side}-side bound. This is mathematical slack; its practical meaning depends on the model units.")
    if violated:
        lines.append("### Constraint checks")
        for name, side, margin in violated:
            lines.append(f"- **{name}** appears beyond its {side}-side bound by approximately {abs(margin):.6g}. Review feasibility tolerances and the reported constraint extraction.")
    if not constraints:
        lines.append("- No supported linear-constraint details were available, so resource/bottleneck suggestions cannot be derived.")

    lines.append("### Suggested next experiments")
    if binding:
        lines.append("- Create a copy of the model and vary one reached bound at a time (for example, by a small percentage), then re-optimize. Compare objective value, feasibility, and runtime.")
    if slack_rows:
        lines.append("- Review constraints with the smallest positive slack first; constraints with large slack may be less restrictive in this particular solution.")
    lines.append("- Compare the current solution with alternative solver configurations and time limits before making operational decisions.")
    lines.append("- Confirm variable meanings, units, and constraint descriptions with the model owner. The MPS file alone may not explain their real-world interpretation.")
    lines.append("\n**Important:** These are screening suggestions, not sensitivity analysis or guaranteed improvements. A binding constraint is not automatically a bottleneck whose relaxation improves the objective.")
    return "\n".join(lines)


# =====================================================
# 6. SOLUTION EXPLORER: MATHEMATICAL + PRACTICAL VIEWS
# =====================================================

def run_solution_explorer(file_path):

    if file_path is None:
        message = "Please upload an MPS or MPS.GZ file."
        return message, message, message, None, None

    try:
        result = adaptive_solve(file_path, time_limit=5)

        def fmt(value):
            if value is None:
                return "Not available"
            if isinstance(value, (int, float)):
                return f"{value:.6f}"
            return str(value)

        status = result["status"].lower()

        if not result["has_solution"]:
            if status == "infeasible":
                explanation = (
                    "SCIP proved that the uploaded mathematical model "
                    "has no feasible solution."
                )
            else:
                explanation = (
                    "SCIP did not find a feasible solution before it stopped. "
                    "This does not by itself prove that the model is infeasible."
                )

            no_solution_view = f"""
# Solution Explorer

## No feasible solution available

**Solver status:** {result['status']}

{explanation}

No decision-variable assignment or evaluated objective value can
be displayed because SCIP did not return a feasible solution.
"""
            return no_solution_view, no_solution_view, "No recommendations are available because no feasible solution was returned.", None, None

        if status == "optimal":
            solution_status = (
                "An optimal solution was found and SCIP proved optimality."
            )
        else:
            solution_status = (
                "A feasible solution was found, but SCIP has not proven "
                "that it is optimal."
            )

        variable_rows = ""
        for variable in result["decision_variables"]:
            variable_rows += (
                f"| `{variable['name']}` | {fmt(variable['value'])} |\n"
            )

        constraint_rows = ""
        for constraint in result["constraints"]:
            lhs = constraint["lower_bound"]
            rhs = constraint["upper_bound"]
            activity = constraint["activity"]

            if lhs is not None and rhs is not None:
                bounds = f"{fmt(lhs)} to {fmt(rhs)}"
                margin = min(activity - lhs, rhs - activity)
            elif lhs is not None:
                bounds = f">= {fmt(lhs)}"
                margin = activity - lhs
            elif rhs is not None:
                bounds = f"<= {fmt(rhs)}"
                margin = rhs - activity
            else:
                bounds = "No finite bounds reported"
                margin = None

            constraint_rows += (
                f"| `{constraint['name']}` | {fmt(activity)} "
                f"| {bounds} | {fmt(margin)} |\n"
            )

        if not constraint_rows:
            constraint_rows = (
                "| No supported linear constraints reported | - | - | - |\n"
            )

        if not variable_rows:
            variable_rows = "| No variable values returned | - |\n"

        mathematical_view = f"""
# Mathematical View

## Solution Status

{solution_status}

| Solver Detail | Result |
|---|---|
| SCIP Status | {result['status']} |
| ML-Selected Strategy | `{result['predicted_configuration']}` |
| Objective Direction | {result['objective_sense']} |
| Objective Value | {fmt(result['objective_value'])} |
| Solver Runtime | {result['runtime_seconds']:.4f} seconds |
| Optimality Gap | {fmt(result['gap'])} |
| Feasible Solutions Found | {result['solutions_found']} |

## Objective Function

```text
{readable_objective(result['objective_function'], result['objective_sense'])}
```

**Evaluated objective value:** {fmt(result['objective_value'])}

## Decision Variables

| Variable Name | Solution Value |
|---|---:|
{variable_rows}

## Linear Constraint Activity

| Constraint | Activity | Bounds | Distance to Nearest Bound |
|---|---:|---|---:|
{constraint_rows}

*Only supported linear constraints are listed. The distance column
is calculated from the reported activity and finite bounds; it is
not a substitute for a full constraint sensitivity analysis.*
"""

        practical_variables = "\n".join(
            f"- **{item['name']}**: selected value = {fmt(item['value'])}"
            for item in result["decision_variables"]
        )

        practical_constraints = "\n".join(
            f"- **{item['name']}**: activity = {fmt(item['activity'])}; "
            f"lower bound = {fmt(item['lower_bound'])}; "
            f"upper bound = {fmt(item['upper_bound'])}"
            for item in result["constraints"]
        )

        if not practical_variables:
            practical_variables = "No variable values were returned."

        if not practical_constraints:
            practical_constraints = (
                "No supported linear constraint details are available."
            )

        practical_view = f"""
# Practical View

## Optimization Outcome

{solution_status}

SCIP found the following variable assignments for the uploaded model.

## Selected Decisions

{practical_variables}

## Objective Outcome

- **Objective direction:** {result['objective_sense']}
- **Objective value:** {fmt(result['objective_value'])}

{objective_business_summary(result)}

## Constraint Usage

{practical_constraints}

{build_rule_based_insights(result)}

## How to Read This Result

- Each decision variable shows the value selected by the solver.
- Constraint activity shows the evaluated left-hand-side value
  for each supported linear constraint.
- Bounds show the allowed range or limit in the mathematical model.
- An optimal status means SCIP proved optimality.
- A feasible non-optimal status means a valid solution was found,
  but optimality was not proven.

**Interpretation note:** MPS files may not include business descriptions
or units. This view therefore does not assume that variables represent
products, money, labour, or any other specific real-world quantity.
"""

        # Create downloadable Markdown reports.
        math_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix="_mathematical_solution.md",
            prefix="solution_",
            delete=False,
            encoding="utf-8"
        )
        math_file.write(mathematical_view)
        math_file.close()

        practical_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix="_practical_solution.md",
            prefix="solution_",
            delete=False,
            encoding="utf-8"
        )
        practical_file.write(practical_view)
        practical_file.close()

        return (
            mathematical_view,
            practical_view,
            build_rule_based_insights(result),
            math_file.name,
            practical_file.name
        )

    except Exception as e:
        error = f"**Solution Explorer Error:** {str(e)}"
        return error, error, error, None, None


# =====================================================
# 7. ORIGINAL PERFORMANCE CHARTS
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
# 8. RETROSPECTIVE ADAPTIVE COMPARISON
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
# 9. INDEPENDENT EVALUATION CHARTS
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
# 10. MODERN DASHBOARD STYLING
# =====================================================

# =====================================================
# BUSINESS ACTION PLAN (FREE, EVIDENCE-BASED)
# =====================================================

def generate_business_action_plan(file_path, business_context):
    """Build a structured, evidence-based action brief from the solver output."""
    if not file_path:
        return "Please upload an MPS or MPS.GZ file first."

    context = (business_context or "").strip()
    try:
        result = adaptive_solve(file_path, time_limit=5)
    except Exception as exc:
        return f"**Analysis could not be completed:** {exc}"

    status = str(result.get("status", "unknown"))
    if not result.get("has_solution"):
        return (
            "## Business action brief\n\n"
            f"**Solver status:** `{status}`\n\n"
            "SCIP did not return a feasible solution in this run. "
            "Do not use this run to make operational decisions. Review the model, "
            "input data, constraints and time limit, then run the analysis again."
        )

    variables = result.get("decision_variables", [])
    constraints = result.get("constraints", [])
    tol = 1e-6
    binding, low_slack, other_constraints = [], [], []

    for item in constraints:
        activity = item.get("activity")
        margins = []
        if item.get("lower_bound") is not None:
            margins.append(("minimum", activity - item["lower_bound"]))
        if item.get("upper_bound") is not None:
            margins.append(("maximum", item["upper_bound"] - activity))
        if not margins:
            continue

        side, margin = min(margins, key=lambda pair: abs(pair[1]))
        if margin < -tol:
            other_constraints.append((item, side, margin, "Review"))
        elif abs(margin) <= tol:
            binding.append((item, side, margin))
        else:
            low_slack.append((item, side, margin))

    objective_value = result.get("objective_value")
    objective_display = (
        f"{float(objective_value):,.6g}" if objective_value is not None
        else "Not available"
    )
    runtime = result.get("runtime_seconds")
    runtime_display = f"{runtime:.4f} sec" if runtime is not None else "Not available"
    gap = result.get("gap")
    gap_display = f"{gap:.4%}" if gap is not None else "Not available"

    if status.lower() == "optimal":
        status_note = "SCIP proved that this solution is optimal for the uploaded model."
    else:
        status_note = (
            "A feasible solution was returned, but optimality has not been proven. "
            "Treat it as a candidate plan rather than a guaranteed best plan."
        )

    decision_table = (
        "| Model variable | Selected value |\n|---|---:|\n"
        + "\n".join(
            f"| `{item['name']}` | {float(item['value']):,.6g} |"
            for item in variables
        )
    ) if variables else "No decision-variable values were returned."

    constraint_rows = []
    for item, side, margin in binding:
        constraint_rows.append(
            f"| `{item['name']}` | {item['activity']:,.6g} | "
            f"{side} bound reached | **At limit** |"
        )
    for item, side, margin in sorted(low_slack, key=lambda row: row[2]):
        constraint_rows.append(
            f"| `{item['name']}` | {item['activity']:,.6g} | "
            f"{side} bound | {margin:,.6g} units remaining |"
        )
    for item, side, margin, label in other_constraints:
        constraint_rows.append(
            f"| `{item['name']}` | {item['activity']:,.6g} | "
            f"{side} bound | Review: {abs(margin):,.6g} beyond bound |"
        )

    constraint_table = (
        "| Constraint | Activity | Nearest side | Interpretation |\n"
        "|---|---:|---|---|\n" + "\n".join(constraint_rows)
    ) if constraint_rows else (
        "No supported finite linear-constraint bounds were available for this report."
    )

    actions = []
    if binding:
        names = ", ".join(f"`{item['name']}`" for item, _, _ in binding[:6])
        actions.append(
            f"**Priority 1 — Review reached limits:** {names} currently sit at a "
            "reported bound. Confirm what each limit represents before changing it."
        )
        actions.append(
            "**Priority 2 — Test a controlled scenario:** make a copy of the model, "
            "change one reached bound at a time with the business owner's approval, "
            "and compare feasibility and objective value."
        )
    elif low_slack:
        names = ", ".join(
            f"`{item['name']}`" for item, _, _ in
            sorted(low_slack, key=lambda row: row[2])[:5]
        )
        actions.append(
            f"**Priority 1 — Review tight constraints:** start with {names}, "
            "which have the smallest positive distance to a reported bound."
        )
    else:
        actions.append(
            "**Priority 1 — Validate model limits:** no exactly binding supported "
            "linear constraint was identified. Confirm that the important real-world "
            "limits are represented correctly."
        )

    actions.extend([
        "**Priority 2 — Validate the selected quantities:** compare the values above "
        "with current demand, inventory, staffing, equipment and policy limits where relevant.",
        "**Priority 3 — Compare alternatives:** run realistic what-if scenarios and "
        "compare objective value, feasibility, optimality gap and runtime.",
        "**Priority 4 — Pilot before rollout:** test an approved plan on a limited "
        "scope, monitor business KPIs and keep a rollback option."
    ])

    sections = [
        "## Business action brief",
        f"> **Run status: {status.upper()}**  \n> {status_note}",
        "### At-a-glance results",
        "| Measure | Result |",
        "|---|---:|",
        f"| Objective value | **{objective_display}** |",
        f"| Objective direction | {result.get('objective_sense', 'Not available')} |",
        f"| ML-selected SCIP strategy | `{result.get('predicted_configuration', 'Not available')}` |",
        f"| Solver runtime | {runtime_display} |",
        f"| Optimality gap | {gap_display} |",
        f"| Feasible solutions found | {result.get('solutions_found', 'Not available')} |",
        "### 1. Recommended decision quantities",
        decision_table,
        objective_business_summary(result),
        "### 2. Constraint and capacity review",
        constraint_table,
        "### 3. Business context used",
        (
            context + "\n\n*The descriptions above are user-supplied. Confirm that each "
            "mapping and unit matches the model before acting on it.*"
            if context else
            "*No business definitions were supplied. MPS variable and constraint "
            "labels do not reliably reveal products, units, money, labour or capacity. "
            "Add those meanings to make the action brief more specific.*"
        ),
        "### 4. Recommended next actions",
        "\n\n".join(f"{i+1}. {action}" for i, action in enumerate(actions)),
        "### 5. Approval checklist",
        "- [ ] Confirm the meaning and unit of each important variable and constraint.",
        "- [ ] Verify that source data and business limits are current.",
        "- [ ] Review reached limits and tight remaining slack with the process owner.",
        "- [ ] Compare at least one realistic alternative scenario.",
        "- [ ] Obtain business-owner approval before changing live operations.",
        (
            "**Decision-support limitation:** These are review steps based on the "
            "reported mathematical solution, not guaranteed business improvements. "
            "A binding constraint is not automatically a bottleneck whose relaxation "
            "will improve the objective. The objective is not money or profit unless "
            "its coefficients and units are confirmed by the model owner."
        )
    ]
    return "\n\n".join(sections)


home_css = """
:root {
    --ink: #172033;
    --muted: #64748b;
    --line: #e5eaf2;
    --surface: #ffffff;
    --canvas: #f5f7fb;
    --blue: #3157d5;
}
.gradio-container {
    max-width: 1500px !important;
    background: linear-gradient(180deg, #f4f7fc 0%, #f8faff 100%) !important;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif !important;
}
body { background: var(--canvas) !important; }
.main-title {
    position: relative;
    overflow: hidden;
    padding: 30px 34px;
    border-radius: 22px;
    margin: 8px 0 22px;
    color: white !important;
    background: linear-gradient(115deg, #101b3b 0%, #203d83 58%, #4269dc 100%);
    box-shadow: 0 14px 34px rgba(29, 55, 125, .16);
}
.main-title:after {
    content: "";
    position: absolute;
    width: 270px; height: 270px;
    border: 1px solid rgba(255,255,255,.16);
    border-radius: 50%;
    right: -65px; top: -135px;
    box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
}
.main-title h1 {
    color: white !important; font-size: clamp(26px, 3vw, 38px) !important;
    letter-spacing: -.8px; margin: 0 0 8px !important;
}
.main-title p { color: #dce7ff !important; margin: 4px 0 !important; }
.eyebrow {
    color: #bcd0ff; text-transform: uppercase; letter-spacing: 2px;
    font-size: 11px; font-weight: 700; margin-bottom: 10px;
}
.section-heading { color: #172033; font-size: 21px; font-weight: 750; margin: 18px 0 6px; }
.section-subtitle { color: #64748b; font-size: 13px; margin: 0 0 14px; }
.stat-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px; margin: 18px 0 24px;
}
.stat-card {
    background: white; border: 1px solid var(--line); border-radius: 16px;
    padding: 19px 20px; box-shadow: 0 8px 24px rgba(25, 42, 75, .055); transition: transform .18s ease, box-shadow .18s ease;
}
.stat-card .stat-label { color: #718096; font-size: 12px; font-weight: 650; }
.stat-card .stat-value { color: #203b83; font-size: 29px; font-weight: 800; margin: 7px 0 2px; }
.stat-card .stat-note { color: #94a3b8; font-size: 11px; }
.panel {
    background: white; border: 1px solid var(--line); border-radius: 16px;
    padding: 20px; margin: 10px 0; box-shadow: 0 4px 16px rgba(25,42,75,.03);
}
.workflow {
    display: grid; grid-template-columns: repeat(5, minmax(0,1fr));
    gap: 10px; margin: 16px 0 22px;
}
.workflow-step {
    background: #f8faff; border: 1px solid #dce5fb; border-radius: 13px;
    padding: 16px 10px; text-align: center; color: #243b72 !important;
    font-weight: 700; font-size: 13px;
}
.feature-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0,1fr));
    gap: 9px; margin-top: 12px;
}
.feature-item {
    background: #f8fafc; border: 1px solid #e8edf5; border-radius: 10px;
    padding: 12px 14px; color: #334155 !important; font-size: 13px;
}
button.primary {
    background: linear-gradient(100deg, #294dc4, #4771e6) !important;
    border: 0 !important; box-shadow: 0 5px 14px rgba(49,87,213,.18);
}
button { border-radius: 10px !important; font-weight: 650 !important; }
.block:focus-within { border-color: #b8c8f3 !important; box-shadow: 0 0 0 3px rgba(49,87,213,.07) !important; }
.prose, .markdown { color: #27364f !important; line-height: 1.72 !important; }\n.prose h2, .markdown h2 { color: #18346f !important; border-bottom: 1px solid #e7edf7; padding-bottom: 9px; }\n.prose h3, .markdown h3 { color: #24458e !important; margin-top: 24px !important; }\n.prose table, .markdown table { width: 100%; border-collapse: collapse; }\n.prose th, .prose td, .markdown th, .markdown td { padding: 10px 12px !important; border-bottom: 1px solid #e8edf5 !important; }\n.prose blockquote, .markdown blockquote { border-left: 4px solid #4771e6; background: #f4f7ff; padding: 10px 16px; border-radius: 0 10px 10px 0; }
.gradio-container .tabs { background: transparent !important; }
.tabs { border: 0 !important; }
.tab-nav { border-bottom: 1px solid #e5eaf2 !important; gap: 5px !important; }
.tab-nav button {
    border-radius: 10px 10px 0 0 !important;
    font-weight: 650 !important; padding: 12px 16px !important;
}
.block, .form, .wrap {
    border-radius: 14px !important;
}
label { color: #34415a !important; font-weight: 650 !important; }
footer { display: none !important; }
@media(max-width: 850px) {
    .stat-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
    .workflow { grid-template-columns: 1fr 1fr; }
}
@media(max-width: 560px) {
    .stat-grid, .feature-grid, .workflow { grid-template-columns: 1fr; }
    .main-title { padding: 24px 20px; }
}
"""

# =====================================================
# 11. REDESIGNED SIX-TAB DASHBOARD
# =====================================================

with gr.Blocks(title="Adaptive Optimization | MILP Strategy Platform") as demo:

    gr.HTML("""
    <div class="main-title">
        <div class="eyebrow">Machine Learning • Mathematical Optimization</div>
        <h1>Adaptive Optimization</h1>
        <p>Intelligent MILP solver configuration powered by a Random Forest model and SCIP</p>
        <p style="font-size:12px; opacity:.82; margin-top:14px">ANALYZE &nbsp; • &nbsp; OPTIMIZE &nbsp; • &nbsp; UNDERSTAND</p>
    </div>
    """)

    with gr.Tabs():
        with gr.Tab("🏗️ System Architecture"):
            with gr.Column():
                gr.Markdown(
                    (
                        open("SYSTEM_ARCHITECTURE.md", encoding="utf-8").read()
                        if os.path.exists(os.path.join(BASE_DIR, "SYSTEM_ARCHITECTURE.md"))
                        else """
# System Architecture

1. **Input:** Upload an MPS or compressed MPS optimization problem.
2. **Feature Extraction:** Extract seven mathematical characteristics.
3. **Machine Learning:** The trained Random Forest classifier predicts a SCIP configuration.
4. **Solver Configuration:** Select default, no_presolve, or no_separation.
5. **Optimization:** SCIP solves the uploaded mathematical model.
6. **Results:** Display solver status, objective value, decision variables, and constraint analysis.

**Workflow:** MPS Input → Feature Extraction → Random Forest Prediction → SCIP Configuration → SCIP Optimization → Solution Analysis.
"""
                    )
                )


        # HOME
        with gr.Tab("⌂  Overview"):
            gr.HTML("""
            <div class="section-heading">Welcome to your optimization workspace</div>
            <div class="section-subtitle">Choose a workflow to analyze a mathematical optimization problem and understand its results.</div>
            <div class="stat-grid">
                <div class="stat-card"><div class="stat-label">MODEL INPUTS</div><div class="stat-value">7</div><div class="stat-note">Extracted problem features</div></div>
                <div class="stat-card"><div class="stat-label">SOLVER OPTIONS</div><div class="stat-value">3</div><div class="stat-note">SCIP configurations</div></div>
                <div class="stat-card"><div class="stat-label">BENCHMARK RUNS</div><div class="stat-value">90</div><div class="stat-note">Recorded solver experiments</div></div>
                <div class="stat-card"><div class="stat-label">TEST INSTANCES</div><div class="stat-value">30</div><div class="stat-note">Benchmark MIPLIB instances</div></div>
            </div>
            <div class="panel">
                <div class="section-heading">How the system works</div>
                <div class="section-subtitle">A machine-learning-guided workflow for MILP solver configuration.</div>
                <div class="workflow">
                    <div class="workflow-step">📁<br><br>Upload MPS</div>
                    <div class="workflow-step">🔎<br><br>Extract Features</div>
                    <div class="workflow-step">🧠<br><br>Random Forest</div>
                    <div class="workflow-step">⚙️<br><br>SCIP Solver</div>
                    <div class="workflow-step">📊<br><br>Explore Results</div>
                </div>
            </div>
            <div class="panel">
                <div class="section-heading">Seven problem characteristics</div>
                <div class="feature-grid">
                    <div class="feature-item">01 &nbsp; Number of variables</div>
                    <div class="feature-item">02 &nbsp; Number of constraints</div>
                    <div class="feature-item">03 &nbsp; Binary variables</div>
                    <div class="feature-item">04 &nbsp; Integer variables</div>
                    <div class="feature-item">05 &nbsp; Continuous variables</div>
                    <div class="feature-item">06 &nbsp; File size (KB)</div>
                    <div class="feature-item">07 &nbsp; Matrix sparsity</div>
                </div>
            </div>
            """)
            gr.Markdown("""
            **Project objective**

            Predict a suitable SCIP solver configuration from mathematical problem characteristics using a trained Random Forest classification model. The selected configuration is then used to solve the uploaded MILP instance.
            """)

        # OPTIMIZE
        with gr.Tab("⚙  Optimize"):
            gr.Markdown("## Run adaptive optimization")
            gr.Markdown("Upload an MPS or compressed MPS file. The system extracts seven features, predicts a solver configuration, and runs SCIP.")
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(label="MILP problem file", file_types=[".mps", ".gz"], type="filepath")
                    run_button = gr.Button("▶  Run optimization", variant="primary", size="lg")
                    gr.Markdown("**Supported formats:** `.mps`, `.mps.gz`")
                with gr.Column(scale=2):
                    output = gr.Markdown(label="Optimization report")
            run_button.click(fn=run_optimization, inputs=file_input, outputs=output)

        # OPTIMIZATION HISTORY
        with gr.Tab("◷ History"):
            gr.Markdown("""
            ## Optimization History

            View previous optimization runs saved by this application.
            Completed runs are stored automatically, including their original MPS files.
            """)

            history_table = gr.Dataframe(
                value=history_dataframe(),
                headers=HISTORY_COLUMNS,
                interactive=False,
                label="Previous optimization runs"
            )

            refresh_history_button = gr.Button(
                "↻ Refresh History",
                variant="primary"
            )

            history_file_dropdown = gr.Dropdown(
                choices=history_file_choices(),
                label="Select a previously uploaded problem file",
                interactive=True
            )

            download_history_button = gr.Button("Download Selected Problem File")
            history_download_output = gr.File(label="Previously uploaded MPS file")

            refresh_history_button.click(
                fn=refresh_history_view,
                inputs=[],
                outputs=[history_table, history_file_dropdown]
            )

            download_history_button.click(
                fn=download_history_file,
                inputs=history_file_dropdown,
                outputs=history_download_output
            )

        # SOLUTION EXPLORER
        with gr.Tab("⌕  Solution Explorer"):
            gr.Markdown("## Understand your solution")
            gr.Markdown("Inspect the solver's actual variable assignments, objective, constraint activity, and automatically generated recommendations.")
            solution_file = gr.File(label="Upload MILP problem for analysis", file_types=[".mps", ".gz"], type="filepath")
            solution_button = gr.Button("Analyze solution", variant="primary", size="lg")
            with gr.Tabs():
                with gr.Tab("📐 Mathematical view"):
                    mathematical_output = gr.Markdown()
                with gr.Tab("💡 Practical view"):
                    practical_output = gr.Markdown()
                with gr.Tab("✨ Free actionable insights"):
                    insights_output = gr.Markdown()
            gr.Markdown("### Downloadable reports")
            with gr.Row():
                mathematical_download = gr.File(label="Mathematical report", interactive=False)
                practical_download = gr.File(label="Practical report", interactive=False)
            solution_button.click(
                fn=run_solution_explorer,
                inputs=solution_file,
                outputs=[mathematical_output, practical_output, insights_output,
                         mathematical_download, practical_download]
            )

        # BUSINESS ACTION PLAN
        with gr.Tab("▣  Business Action Plan"):
            gr.Markdown("## Business decision brief")
            gr.Markdown("Generate a structured report with selected decision quantities, objective interpretation, constraint usage, prioritized next steps and an approval checklist. Recommendations are based on solver output and any business definitions you provide.")
            business_file = gr.File(label="Upload MILP problem", file_types=[".mps", ".gz"], type="filepath")
            business_context = gr.Textbox(
                label="Business context and model-name definitions (optional)",
                placeholder="Describe the process and map model names to real meanings. Example: TABLES = tables to manufacture; LABOR = available labour constraint; WOOD = wood resource limit. State units and objective meaning only if known.",
                lines=5
            )
            business_button = gr.Button("Generate business decision brief", variant="primary", size="lg")
            business_output = gr.Markdown()
            business_button.click(
                fn=generate_business_action_plan,
                inputs=[business_file, business_context],
                outputs=business_output
            )

        # PERFORMANCE
        with gr.Tab("▥  Performance"):
            gr.Markdown("## Benchmark performance")
            gr.Markdown("Historical benchmark results from 30 MIPLIB instances, three fixed solver configurations, and 90 recorded SCIP runs.")
            with gr.Row():
                with gr.Column():
                    gr.Plot(value=fig_status)
                with gr.Column():
                    gr.Plot(value=fig_solutions)
            with gr.Row():
                with gr.Column():
                    gr.Plot(value=fig_runtime)
                with gr.Column():
                    gr.Plot(value=fig_adaptive)
            gr.Markdown("""
            **Experimental notes**

            - The benchmark contains 90 fixed-configuration SCIP runs.
            - The retrospective adaptive comparison summarizes previously recorded outcomes.
            - It is not an independent end-to-end adaptive benchmark.
            """)

        # INDEPENDENT EVALUATION
        with gr.Tab("◷  Independent tests"):
            gr.Markdown("## Independent test evaluation")
            gr.Markdown("Evaluation on 10 independent test instances, with 30 fixed-configuration runs and 10 adaptive runs.")
            gr.HTML("""
            <div class="stat-grid">
                <div class="stat-card"><div class="stat-label">INDEPENDENT INSTANCES</div><div class="stat-value">10</div><div class="stat-note">Separate test set</div></div>
                <div class="stat-card"><div class="stat-label">FIXED RUNS</div><div class="stat-value">30</div><div class="stat-note">Three fixed configurations</div></div>
                <div class="stat-card"><div class="stat-label">ADAPTIVE RUNS</div><div class="stat-value">10</div><div class="stat-note">ML-selected configurations</div></div>
                <div class="stat-card"><div class="stat-label">AVG. END-TO-END</div><div class="stat-value">7.388s</div><div class="stat-note">Recorded adaptive average</div></div>
            </div>
            """)
            with gr.Row():
                with gr.Column():
                    gr.Plot(value=fig_independent_timeout)
                with gr.Column():
                    gr.Plot(value=fig_independent_runtime)
            gr.Plot(value=fig_independent_overhead)
            gr.Markdown("""
            **Evaluation notes**

            - All 10 adaptive runs reached the time limit in this test set.
            - These preliminary results do not establish that adaptive selection consistently outperforms fixed configurations.
            """)

        # ABOUT
        with gr.Tab("ⓘ  About"):
            gr.Markdown("""
            ## About the project

            **Adaptive Strategy Selection for Mathematical Optimization**

            An ML-assisted approach that predicts a suitable solver configuration for Mixed-Integer Linear Programming (MILP) problems.

            ### Technology stack

            | Component | Technology |
            |---|---|
            | Programming language | Python |
            | Machine learning | Random Forest Classifier |
            | ML framework | Scikit-learn |
            | Optimization solver | SCIP / PySCIPOpt |
            | Data processing | Pandas, NumPy |
            | Visualizations | Plotly |
            | Dashboard | Gradio |

            ### Project workflow

            1. Upload an MPS optimization problem.
            2. Extract seven mathematical features.
            3. Predict a solver configuration using the trained model.
            4. Execute optimization using SCIP.
            5. Review the solution, insights, and benchmark evaluation.

            **Department:** Artificial Intelligence and Machine Learning
            """)


# =====================================================
# 12. START SERVER
# =====================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
        css=home_css,
        theme=gr.themes.Soft(
            primary_hue="blue",
            neutral_hue="slate"
        )
    )
