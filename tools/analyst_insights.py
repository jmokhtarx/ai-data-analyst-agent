"""Descriptive, evidence-based analysis of relationships and dataset patterns."""

import itertools
import math
import re

import numpy as np
import pandas as pd

from tools.dataset_loader import coerce_numeric, parse_dates

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None


def is_price_anomaly_question(question):
    text = question.lower()
    price = re.search(r"\b(prices?|pricing|expensive products?)\b", text)
    anomaly = re.search(r"\b(unusual|unusually|suspicious|anomal(?:y|ies|ous)|outliers?|errors?|invalid)\b", text)
    return bool(price and anomaly)


def is_product_revenue_question(question):
    """Recognize unfiltered product revenue rankings and contribution questions."""
    text = question.lower()
    if not (re.search(r"\b(products?|items?|skus?)\b", text) and re.search(r"\brevenue\b", text)):
        return False
    if not re.search(r"\b(top|highest|most|rank(?:ing|ed|s)?|contribut(?:e|es|ion|ions|ing)|"
                     r"shares?|percent(?:age)?|proportion|leading)\b", text):
        return False
    # Leave filtered or time-limited requests to the query planner.
    return not re.search(r"\b(where|between|during|since|after|before|excluding|filtered|last)\b|"
                         r"\b(?:in|for)\s+(?!(?:(?:the|this|my) )?current (?:data|dataset)\b|"
                         r"(?:the|this|my) (?:data|dataset)\b|terms of\b)", text)


def is_total_revenue_question(question):
    """Recognize an ungrouped, unfiltered request for total revenue or sales."""
    text = question.lower()
    if re.search(r"\b(products?|items?|skus?|regions?|categories|customers?)\b", text):
        return False
    if re.search(r"\b(by|across|per|each|group(?:ed)?|rank(?:ing|ed)?|top|bottom)\b", text):
        return False
    if re.search(r"\b(where|between|during|since|after|before|excluding|filtered|last|and|or|versus)\b", text):
        return False
    if re.search(r"\b(?:for|in|on|from|with)\s+(?!(?:(?:the|this|my|current)\s+)*(?:data|dataset)\b)", text):
        return False
    return bool(re.search(
        r"\b(?:total|overall|sum(?:\s+of)?)\s+(?:recorded\s+)?(?:revenue|sales)\b|"
        r"\b(?:revenue|sales)\s+(?:total|overall)\b|"
        r"\bhow\s+much\s+(?:revenue|sales)\b",
        text,
    ))


def analytical_intent(question):
    """Route explicit analytical intents before the chart-oriented planner."""
    text = question.lower().strip()
    if re.search(r"\b(chart|plot|graph|visuali[sz]e|heatmap|scatter)\b", text):
        return None
    if re.search(r"\b(forecast|forecasting|predict|prediction|causation|causal|causality|cause|causes|caused|causing)\b", text):
        return "unsupported"
    if re.search(r"\b(relationship|relationships|related|correlation|correlations|association|associated|correlate)\b", text):
        return "relationships"
    if is_price_anomaly_question(question):
        return "price_anomalies"
    if re.search(r"\b(what is driving|what drives|potential drivers of)\b", text):
        return "drivers"
    if is_product_revenue_question(question):
        return "product_revenue"
    if re.search(r"\b(key insights|main insights|key findings|patterns|unusual values|outliers|"
                 r"what is driving|what drives|what stands out|what should i know)\b", text):
        return "insights"
    return None


def _identifier(name):
    return bool(re.search(r"\b(id|identifier|code|sku|uuid|index)\b", str(name).replace("_", " "), re.IGNORECASE))


def column_role(name, kind):
    """Describe a likely analytical role without asserting business semantics."""
    if _identifier(name):
        return "possible identifier for matching records"
    return {
        "numerical": "numeric measure for comparisons",
        "categorical": "grouping field",
        "datetime": "time field for trends",
        "text": "free-text field",
    }.get(kind, "type not determined")


def columns_in_question(question, columns):
    """Return exact dataset column-name mentions in question order."""
    matches = []
    for col in columns:
        name = str(col)
        for match in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", question, re.IGNORECASE):
            matches.append((match.start(), match.end(), col))
    # Prefer the full name when one column name contains another.
    selected = []
    spans = []
    for start, end, col in sorted(matches, key=lambda m: (-(m[1] - m[0]), m[0])):
        if col not in selected and not any(start < b and end > a for a, b in spans):
            selected.append(col)
            spans.append((start, end))
    return selected


def _kind_map(profile):
    return {c["name"]: c["detected_type"] for c in profile["columns_profile"]}


def _clean(series, kind):
    if kind == "numerical":
        return coerce_numeric(series)
    if kind == "datetime":
        return parse_dates(series)
    return series


def _number(value):
    return f"{float(value):,.4g}"


def _pair(df, kinds, left, right):
    a, b = kinds[left], kinds[right]
    values = pd.DataFrame({"a": _clean(df[left], a), "b": _clean(df[right], b)}).dropna()
    n = len(values)
    evidence = {"columns": [left, right], "n": n, "excluded": len(df) - n}
    if n < 3:
        return {**evidence, "limitation": "Fewer than three complete, valid pairs."}
    if a == b == "numerical":
        x, y = values["a"].astype(float), values["b"].astype(float)
        if x.nunique() < 2 or y.nunique() < 2:
            return {**evidence, "limitation": "A variable is constant, so correlation is undefined."}
        return {**evidence, "method": "correlation", "pearson": float(x.corr(y)),
                "spearman": float(x.rank().corr(y.rank()))}
    if "datetime" in (a, b):
        if a == b:
            return {**evidence, "limitation": "Two date columns require a specified interval or duration."}
        date_key, other_key = ("a", "b") if a == "datetime" else ("b", "a")
        other_kind = b if a == "datetime" else a
        month = values[date_key].dt.tz_localize(None).dt.to_period("M").astype(str)
        if other_kind == "numerical":
            grouped = values[other_key].astype(float).groupby(month).agg(["mean", "count"]).sort_index()
            return {**evidence, "method": "monthly_mean", "periods": [
                {"month": str(k), "mean": float(v["mean"]), "count": int(v["count"])}
                for k, v in grouped.iterrows()
            ]}
        if other_kind == "categorical" and values[other_key].nunique() <= 20:
            table = pd.crosstab(month, values[other_key]).sort_index()
            return {**evidence, "method": "monthly_category", "periods": [
                {"month": str(k), "category": str(row.idxmax()), "count": int(row.max()), "total": int(row.sum())}
                for k, row in table.iterrows()
            ]}
        return {**evidence, "limitation": "Time analysis requires a numeric or low-cardinality category."}
    if {a, b} == {"numerical", "categorical"}:
        num, cat = ("a", "b") if a == "numerical" else ("b", "a")
        if values[cat].nunique() > 20:
            return {**evidence, "limitation": "Too many categories for a useful group comparison."}
        values[num] = values[num].astype(float)
        groups = values.groupby(cat, observed=True)[num]
        summary = groups.agg(["mean", "count"])
        if len(summary) < 2:
            return {**evidence, "limitation": "At least two categories are required."}
        total = float(((values[num] - values[num].mean()) ** 2).sum())
        between = float((summary["count"] * (summary["mean"] - values[num].mean()) ** 2).sum())
        result = {**evidence, "method": "group_means", "eta_squared": between / total if total else None,
                  "groups": [{"name": str(k), "mean": float(v["mean"]), "count": int(v["count"])}
                             for k, v in summary.sort_values("mean", ascending=False).iterrows()]}
        if scipy_stats is not None and len(summary) == 2 and summary["count"].min() >= 2:
            samples = [g.to_numpy() for _, g in groups]
            if any(np.var(g) > 0 for g in samples):
                p = float(scipy_stats.ttest_ind(*samples, equal_var=False).pvalue)
                result["welch_p"] = p if math.isfinite(p) else None
        elif scipy_stats is not None and len(summary) > 2 and summary["count"].min() >= 2:
            samples = [g.to_numpy() for _, g in groups]
            if values[num].nunique() > 1:
                p = float(scipy_stats.kruskal(*samples).pvalue)
                result["kruskal_p"] = p if math.isfinite(p) else None
        return result
    if a == b == "categorical":
        if max(values["a"].nunique(), values["b"].nunique()) > 20:
            return {**evidence, "limitation": "Too many categories for a useful contingency table."}
        table = pd.crosstab(values["a"], values["b"])
        if min(table.shape) < 2:
            return {**evidence, "limitation": "Both columns need at least two categories."}
        observed = table.to_numpy(dtype=float)
        expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
        chi = float(((observed - expected) ** 2 / expected).sum())
        result = {**evidence, "method": "contingency", "chi_square": chi,
                  "cramers_v": math.sqrt(chi / (n * (min(table.shape) - 1))),
                  "small_expected": int((expected < 5).sum()),
                  "table": [{"a": str(k), "counts": {str(c): int(v) for c, v in row.items()}}
                            for k, row in table.iterrows()]}
        if scipy_stats is not None:
            result["p_value"] = float(scipy_stats.chi2.sf(chi, (table.shape[0] - 1) * (table.shape[1] - 1)))
        return result
    return {**evidence, "limitation": "This combination has no supported statistical method."}


def relationship_analysis(df, profile, question):
    """Analyze named pairs, or one representative pair per type combination."""
    kinds = _kind_map(profile)
    named = columns_in_question(question, kinds)
    if len(named) == 1:
        return {"error": "Please specify the other column you want to compare."}
    if len(named) > 2:
        return {"error": "Please choose two columns for a specific relationship comparison."}
    if not named and re.search(r"\bbetween\b", question, re.IGNORECASE) and not re.search(
        r"\bbetween\s+(?:the\s+)?(?:columns|features|variables|fields)\b", question, re.IGNORECASE
    ):
        return {"error": "Please name two existing columns to compare."}
    if named:
        pairs = [tuple(named)]
    else:
        candidates = [
            col for col, kind in kinds.items()
            if kind in {"numerical", "categorical", "datetime"}
            and not _identifier(col)
            and df[col].nunique(dropna=True) > 1
            and (kind != "categorical" or df[col].nunique(dropna=True) <= 20)
        ][:10]
        pairs = itertools.combinations(candidates, 2)
    selected = {}
    for left, right in pairs:
        result = _pair(df, kinds, left, right)
        method = result.get("method", "unavailable")
        if named:
            roles = _business_roles(profile)
            if (method == "correlation" and roles.get("product") is not None
                    and {left, right} == {roles.get("price"), roles.get("quantity")}):
                context = _within_product_context(df, left, right, roles["product"])
                if context:
                    result["product_context"] = context
            return {"findings": [result]}
        if method == "unavailable":
            continue
        key = tuple(sorted((kinds[left], kinds[right])))
        strength = abs(result.get("pearson", 0)) if method == "correlation" else (
            result.get("eta_squared") or result.get("cramers_v") or 0
        )
        if key not in selected or strength > selected[key][0]:
            selected[key] = (strength, result)
    return {"findings": [item[1] for item in selected.values()],
            "scope": "Representative pairs among up to ten non-identifier, supported columns."}


def _within_product_context(df, left, right, product):
    """Compare pooled and product-centered correlations on the same eligible rows."""
    values = pd.DataFrame({"x": _clean(df[left], "numerical"), "y": _clean(df[right], "numerical"),
                           "product": df[product]}).dropna()
    counts = values["product"].value_counts()
    eligible = counts[counts >= 10].index
    if len(eligible) < 2:
        return None
    values = values[values["product"].isin(eligible)].copy()
    values[["x", "y"]] = values[["x", "y"]].astype(float)
    centered = values[["x", "y"]] - values.groupby("product")[["x", "y"]].transform("mean")
    if centered["x"].nunique() < 2 or centered["y"].nunique() < 2:
        return None
    return {"product_column": product, "groups": len(eligible), "n": len(values),
            "pooled": float(values["x"].corr(values["y"])),
            "centered": float(centered["x"].corr(centered["y"]))}


def driver_analysis(df, profile, question):
    """Compare a specified outcome with candidate features without inferring causes."""
    kinds = _kind_map(profile)
    named = columns_in_question(question, kinds)
    if len(named) != 1:
        return {"error": "Which outcome column should I investigate for possible associations?"}
    target = named[0]
    if kinds[target] not in {"numerical", "categorical", "datetime"}:
        return {"error": "Choose a numeric, categorical or date outcome column."}
    findings = []
    for col, kind in kinds.items():
        if col == target or _identifier(col) or kind not in {"numerical", "categorical", "datetime"}:
            continue
        if kind == "categorical" and df[col].nunique(dropna=True) > 20:
            continue
        finding = _pair(df, kinds, target, col)
        if "method" in finding:
            findings.append(finding)
        if len(findings) == 5:
            break
    return {"findings": findings, "scope": f"Observed associations with {target}; these cannot establish causes."}


def format_relationships(result):
    if "error" in result:
        return result["error"]
    findings = result.get("findings", [])
    if not findings:
        return "There are no usable pairs of supported columns to compare."
    lines = [result["scope"]] if result.get("scope") else []
    for finding in findings:
        left, right = finding["columns"]
        n = finding["n"]
        prefix = f"{left} and {right} (n={n:,}, excluded {finding['excluded']:,} missing/invalid)"
        if "limitation" in finding:
            lines.append(f"- {prefix}. {finding['limitation']}")
            continue
        method = finding["method"]
        if method == "correlation":
            r = finding["pearson"]
            direction = "positive" if r > 0 else "negative" if r < 0 else "no linear"
            strength = "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.7 else "strong"
            lines.append(f"- {prefix} show a {strength} {direction} association (Pearson r={r:.3f}, "
                         f"Spearman rho={finding['spearman']:.3f}).")
            rho = finding["spearman"]
            rank_strength = "weak" if abs(rho) < 0.3 else "moderate" if abs(rho) < 0.7 else "strong"
            rank_direction = "positive" if rho > 0 else "negative" if rho < 0 else "no monotonic"
            lines.append(f"  Pearson describes the linear association. Spearman describes the rank-based "
                         f"association, which is {rank_strength} and {rank_direction}.")
            if abs(r - rho) >= 0.15:
                lines.append("  The difference may reflect ties, extreme values or a nonlinear pattern. "
                             "These coefficients alone cannot distinguish those explanations.")
            context = finding.get("product_context")
            if context:
                lines.append(f"  Across {context['groups']} product groups with at least 10 valid pairs each "
                             f"(n={context['n']:,}), pooled Pearson r={context['pooled']:.3f}. "
                             f"After subtracting each product's mean, r={context['centered']:.3f}. "
                             "This comparison helps assess whether product mix contributes to the overall pattern.")
                if abs(context["pooled"]) - abs(context["centered"]) >= 0.15:
                    lines.append("  The weaker within-product association suggests differences between products "
                                 "may contribute to the pooled pattern.")
        elif method == "group_means":
            groups = finding["groups"]
            high, low = groups[0], groups[-1]
            eta = finding["eta_squared"]
            effect = f" Eta squared is {eta:.3f}." if eta is not None else " Overall variation is zero."
            if math.isclose(high["mean"], low["mean"]):
                lines.append(f"- {prefix} have the same observed group mean {_number(high['mean'])}.{effect}")
            else:
                lines.append(f"- {prefix} differ by group. {high['name']} has mean {_number(high['mean'])} "
                             f"(n={high['count']}), versus {_number(low['mean'])} for {low['name']} "
                             f"(n={low['count']}).{effect}")
            if not math.isclose(high["mean"], low["mean"]):
                lines.append(f"  The observed gap in group means is {_number(high['mean'] - low['mean'])}. "
                             "Other differences between groups may contribute.")
        elif method == "contingency":
            lines.append(f"- {prefix} have Cramér's V={finding['cramers_v']:.3f} "
                         f"and chi-square={finding['chi_square']:.3f}.")
            lines.append("  Cramér's V measures the strength of categorical association on a 0–1 scale.")
            if finding["small_expected"]:
                lines.append("  Some expected cell counts are below five; chi-square inference may be unreliable.")
        elif method == "monthly_mean":
            periods = finding["periods"]
            first, last = periods[0], periods[-1]
            if len(periods) == 1:
                lines.append(f"- {prefix}: the mean in {first['month']} was {_number(first['mean'])}. "
                             "One month cannot establish a trend.")
            else:
                lines.append(f"- {prefix}: monthly mean moved from {_number(first['mean'])} in {first['month']} "
                             f"(n={first['count']}) to {_number(last['mean'])} in {last['month']} "
                             f"(n={last['count']}).")
            if len(periods) > 1:
                lines.append("  Monthly values: " + "; ".join(
                    f"{p['month']} {_number(p['mean'])} (n={p['count']})" for p in periods[:12]) + ".")
                lines.append("  These are averages of recorded observations in each month. "
                             "Changes may reflect the mix of records.")
        elif method == "monthly_category":
            lines.append(f"- {prefix}: most frequent category by month is " + "; ".join(
                f"{p['month']} {p['category']} ({p['count']}/{p['total']})" for p in finding["periods"][:12]) + ".")
        if n < 10:
            lines.append("  The sample is small, so treat the pattern cautiously.")
    lines.append("These are observed associations and comparisons. They do not establish causation.")
    return "\n".join(lines)


def _profile_insights(df, profile):
    """Compute data-quality, distribution and range findings without causal claims."""
    findings = []
    evidence = []
    for column in profile["columns_profile"]:
        name, kind = column["name"], column["detected_type"]
        if column["missing_values"]:
            findings.append(f"{name} has {column['missing_values']:,} missing values out of {len(df):,} rows.")
            evidence.append({"column": name, "method": "missing_count", "count": column["missing_values"]})
        if _identifier(name):
            continue
        if kind == "numerical":
            cleaned = _clean(df[name], kind)
            invalid = int((df[name].notna() & cleaned.isna()).sum())
            if invalid:
                findings.append(f"{name} has {invalid:,} invalid numeric values, excluded from its summary.")
                evidence.append({"column": name, "method": "invalid_count", "count": invalid})
            values = cleaned.dropna().astype(float)
            if values.empty:
                continue
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            evidence.append({"column": name, "method": "distribution", "n": len(values),
                             "median": float(median), "min": float(values.min()), "max": float(values.max())})
            findings.append(f"{name} has median {_number(median)} and range "
                            f"{_number(values.min())}–{_number(values.max())} (n={len(values):,}).")
            if len(values) >= 4 and q3 > q1:
                outliers = int(((values < q1 - 1.5 * (q3 - q1)) | (values > q3 + 1.5 * (q3 - q1))).sum())
                if outliers:
                    evidence.append({"column": name, "method": "iqr_outliers", "count": outliers,
                                     "q1": float(q1), "q3": float(q3)})
                    findings.append(f"{name} has {outliers:,} values outside the 1.5×IQR fences. "
                                    "These are unusual observations, not necessarily errors.")
        elif kind == "categorical" and column["unique_values"] <= 20:
            counts = df[name].value_counts(dropna=True)
            if not counts.empty:
                evidence.append({"column": name, "method": "frequency", "value": str(counts.index[0]),
                                 "count": int(counts.iloc[0]), "n": int(counts.sum())})
                findings.append(f"{name} is most often {counts.index[0]!s} "
                                f"({int(counts.iloc[0]):,} of {int(counts.sum()):,} nonmissing values).")
        elif kind == "datetime":
            dates = _clean(df[name], kind).dropna()
            if not dates.empty:
                evidence.append({"column": name, "method": "date_range", "min": str(dates.min().date()),
                                 "max": str(dates.max().date())})
                findings.append(f"{name} covers {dates.min().date()} through {dates.max().date()}.")
    if profile["duplicate_rows"]:
        findings.insert(0, f"There are {profile['duplicate_rows']:,} duplicate rows.")
        evidence.append({"method": "duplicate_count", "count": profile["duplicate_rows"]})
    return {"findings": findings, "evidence": evidence}


_BUSINESS_ROLE_ALIASES = {
        "product": {"product", "product name", "item", "item name", "sku"},
        "quantity": {"quantity", "qty", "quantity ordered", "quantity sold", "units sold", "units ordered"},
        "price": {"price", "price each", "unit price", "price per unit"},
        "revenue": {"revenue", "sales revenue", "total revenue", "line revenue", "sales amount", "total sales"},
        "order": {"order id", "order number", "order no", "order identifier"},
        "date": {"order date", "transaction date", "sale date", "sales date", "date"},
        "region": {"region", "sales region", "state", "province", "country", "city"},
}


def _business_columns(profile, role):
    names = _BUSINESS_ROLE_ALIASES[role]
    return [c["name"] for c in profile["columns_profile"]
            if re.sub(r"[^\w]+", " ", str(c["name"]).lower().replace("_", " ")).strip() in names]


def _business_roles(profile):
    """Recognize explicit metric names conservatively; ambiguous fields stay unassigned."""
    roles = {}
    for role in _BUSINESS_ROLE_ALIASES:
        matches = _business_columns(profile, role)
        if len(matches) == 1:
            roles[role] = matches[0]
    return roles


def is_estimated_total_revenue_question(question, profile):
    """Use the deterministic estimate only when revenue is absent but its inputs exist."""
    if not is_total_revenue_question(question):
        return False
    roles = _business_roles(profile)
    return not _business_columns(profile, "revenue") and {"quantity", "price"} <= set(roles)


def _region_values(df, roles):
    if "region" in roles:
        return df[roles["region"]], str(roles["region"])
    addresses = [c for c in df.columns if str(c).strip().lower().replace("_", " ") == "purchase address"]
    if len(addresses) != 1:
        return None, None
    # Accept only a state abbreviation followed by a US ZIP at the end of the address.
    states = {
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY",
        "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND",
        "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
    }
    source = df[addresses[0]].astype("string")
    extracted = source.str.extract(r",\s*([A-Z]{2})\s+\d{5}(?:-\d{4})?\s*$", expand=False)
    extracted = extracted.where(extracted.isin(states))
    if source.notna().sum() and extracted.notna().sum() / source.notna().sum() >= 0.9:
        return extracted, "state extracted from purchase address"
    return None, None


def _business_number(value):
    return f"{float(value):,.2f}".rstrip("0").rstrip(".")


def _quality_columns(profile):
    quality = profile.get("ingestion_quality") or {}
    return {item["column"]: item for item in quality.get("columns", [])}


def _business_metrics(df, roles, profile):
    metrics = pd.DataFrame(index=df.index)
    for key in ("quantity", "price", "revenue"):
        if key in roles:
            metrics[key] = _clean(df[roles[key]], "numerical").astype("Float64")
    estimated = (not _business_columns(profile, "revenue")
                 and {"quantity", "price"} <= set(metrics.columns))
    if estimated:
        metrics["revenue"] = (metrics["quantity"] * metrics["price"]).replace([np.inf, -np.inf], pd.NA)
    return metrics, estimated


def _product_revenue_totals(metrics, products):
    return (metrics["revenue"].groupby(products, observed=True).sum(min_count=1)
            .dropna().sort_values(ascending=False, kind="stable"))


def product_revenue_analysis(df, profile, question):
    """Rank products using the same revenue metric and grouping as business insights."""
    roles = _business_roles(profile)
    metrics, estimated = _business_metrics(df, roles, profile)
    if "product" not in roles or "revenue" not in metrics:
        return {"product_revenue_error": "Please identify the product and revenue columns, or the quantity and unit-price columns."}
    grouped = _product_revenue_totals(metrics, df[roles["product"]])
    if grouped.empty:
        return {"product_revenue_error": "No valid categorized revenue values are available to rank products."}
    categorized_total = float(grouped.sum())
    all_valid_total = float(metrics["revenue"].sum())
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10}
    match = re.search(r"\btop\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", question, re.IGNORECASE)
    if match:
        value = match.group(1).lower()
        requested = int(value) if value.isdigit() else words[value]
        if requested < 1:
            return {"product_revenue_error": "Please request at least one product."}
    else:
        requested = len(grouped) if re.search(r"\b(each|rank|ranking)\b", question, re.IGNORECASE) else 3
    selected = grouped.iloc[:requested]
    products = [{"product": str(name), "revenue": float(value),
                 "share": float(value) / categorized_total if categorized_total > 0 else None}
                for name, value in selected.iloc[:20].items()]
    top_sum = float(grouped.iloc[:3].sum())
    return {"product_revenue": {"products": products, "estimated": estimated,
            "categorized_total": categorized_total, "all_valid_total": all_valid_total,
            "top_share": top_sum / categorized_total if categorized_total > 0 else None,
            "top_three_revenue": top_sum, "top_count": min(3, len(grouped)),
            "selected_count": len(selected), "selected_revenue": float(selected.sum()),
            "explicit_top": bool(match), "categorized_products": len(grouped)},
            "ingestion_quality": profile.get("ingestion_quality")}


def total_revenue_analysis(df, profile):
    """Sum recorded or estimated line revenue using only valid source values."""
    roles = _business_roles(profile)
    metrics, estimated = _business_metrics(df, roles, profile)
    revenue_columns = _business_columns(profile, "revenue")
    if len(revenue_columns) > 1:
        return {"total_revenue_error": "Multiple revenue columns were found. Please specify which to total."}
    if "revenue" not in metrics:
        return {"total_revenue_error": (
            "I couldn't identify a revenue column or both a quantity and unit-price column. "
            "Please specify the revenue measure to total."
        )}

    values = metrics["revenue"].dropna().astype(float)
    if values.empty:
        return {"total_revenue_error": "No valid revenue values are available to total."}
    return {"total_revenue": {
        "value": float(values.sum()),
        "estimated": estimated,
        "valid_rows": int(values.size),
        "excluded_rows": int(len(df) - values.size),
        "columns": ([roles["quantity"], roles["price"]] if estimated else [roles["revenue"]]),
    }, "ingestion_quality": profile.get("ingestion_quality")}


def _business_insights(df, profile):
    """Compute a short, ranked set of findings from explicitly identified business fields."""
    roles = _business_roles(profile)
    product, quantity, price = (roles.get(k) for k in ("product", "quantity", "price"))
    revenue, order, date = (roles.get(k) for k in ("revenue", "order", "date"))
    region_values, region_label = _region_values(df, roles)
    if not product and region_values is None and not date:
        return None

    metrics, estimated = _business_metrics(df, roles, profile)
    label = "estimated line revenue" if estimated else "recorded revenue"
    findings, evidence, interpretations, next_steps = [], [], [], []

    def add(method, text, **values):
        findings.append(text)
        evidence.append({"method": method, **values})

    if product is not None and "revenue" in metrics:
        grouped = _product_revenue_totals(metrics, df[product])
        if len(grouped) >= 2:
            top, bottom = grouped.index[0], grouped.index[-1]
            total = float(grouped.sum())
            top_value, bottom_value = float(grouped.iloc[0]), float(grouped.iloc[-1])
            share = top_value / total if total > 0 and (grouped >= 0).all() else None
            suffix = f" ({share:.1%} of categorized revenue)" if share is not None else ""
            tied = int((grouped == grouped.iloc[0]).sum())
            if tied == len(grouped):
                finding = f"All {len(grouped)} products have the same {label} of {_business_number(top_value)}."
            else:
                leader = f"{top} leads" if tied == 1 else f"{tied} products tie for the lead in"
                finding = (f"{leader} {label} at {_business_number(top_value)}{suffix}; "
                           f"{bottom} is lowest at {_business_number(bottom_value)}.")
            add("product_revenue", finding, product=str(top) if tied == 1 else None, top=top_value,
                bottom_product=str(bottom), bottom=bottom_value, total=total, share=share, estimated=estimated)
            if len(grouped) > 3 and total > 0 and (grouped >= 0).all():
                top_three = float(grouped.iloc[:3].sum()) / total
                add("top_three_share", f"The top three products account for {top_three:.1%} of categorized {label}.",
                    share=top_three)
            if tied == 1 and share is not None and share >= max(0.35, 1.5 / len(grouped)):
                interpretations.append(f"Revenue is concentrated in {top}, so changes in its sales could materially affect the total.")
                if metrics["revenue"].notna().sum() >= 5:
                    next_steps.append(f"Review {top}'s availability and sales mix to understand the concentration.")

    if product is not None and "quantity" in metrics:
        units = metrics["quantity"].groupby(df[product], observed=True).sum(min_count=1).dropna().sort_values(ascending=False)
        if len(units) >= 2:
            leader, amount = str(units.index[0]), float(units.iloc[0])
            total = float(units.sum())
            tied = int((units == units.iloc[0]).sum())
            subject = f"{leader} has the highest" if tied == 1 else f"{tied} products tie for the highest"
            add("product_quantity", f"{subject} recorded quantity at {_business_number(amount)} "
                f"of {_business_number(total)} units across categorized records.", product=leader if tied == 1 else None,
                quantity=amount, total=total)
            revenue_leader = next((e["product"] for e in evidence if e["method"] == "product_revenue"), None)
            if tied == 1 and revenue_leader and revenue_leader != leader:
                interpretations.append(f"{leader} leads by units while {revenue_leader} leads by revenue. "
                                       "Unit prices can change the ranking.")
                if len(df) >= 5:
                    next_steps.append(f"Compare prices and quantities for {leader} and {revenue_leader} "
                                      "to understand the different rankings.")

    if date is not None and "revenue" in metrics:
        dates = parse_dates(df[date])
        monthly = metrics["revenue"].groupby(dates.dt.strftime("%Y-%m")).sum(min_count=1).dropna().sort_index()
        if len(monthly) >= 2:
            first, last = str(monthly.index[0]), str(monthly.index[-1])
            start, end = float(monthly.iloc[0]), float(monthly.iloc[-1])
            change = (end - start) / start if start > 0 and end >= 0 else None
            valid_dates = dates.where(metrics["revenue"].notna()).dropna()
            first_day, last_day = valid_dates.min(), valid_dates.max()
            partial = first_day.day != 1 or last_day.day != last_day.days_in_month
            suffix = f" ({change:+.1%})" if change is not None and not partial else ""
            add("monthly_revenue", f"{label.capitalize()} was {_business_number(start)} in {first} and "
                f"{_business_number(end)} in {last}{suffix} across recorded dates.", first=first, last=last,
                start=start, end=end, change=change, partial=partial)
            interpretations.append("The endpoint months have partial date coverage, so their totals are not directly comparable."
                                   if partial else "Monthly totals may reflect changes in product mix or missing records.")
            if len(df) >= 5 and (partial or (change is not None and abs(change) >= 0.2)):
                next_steps.append(f"Check coverage and product mix in {first} and {last} before interpreting the change.")

    if region_values is not None and "revenue" in metrics:
        areas = metrics["revenue"].groupby(region_values, observed=True).sum(min_count=1).dropna().sort_values(ascending=False)
        if 2 <= len(areas) <= 100:
            add("regional_revenue", f"{areas.index[0]} leads {label} by {region_label} at {_business_number(areas.iloc[0])}, "
                f"compared with {_business_number(areas.iloc[-1])} in {areas.index[-1]}.",
                leader=str(areas.index[0]), top=float(areas.iloc[0]), bottom=float(areas.iloc[-1]))

    if not findings:
        return None
    if order is not None:
        ids = df[order].dropna()
        header = ids.astype(str).str.strip().str.casefold() == str(order).strip().casefold()
        count = int(ids[~header].nunique())
        suffix = " after excluding repeated column headers" if header.any() else ""
        add("orders", f"The {len(df):,} records contain {count:,} distinct nonmissing order IDs{suffix}.",
            records=len(df), orders=count)
    quality_by_column = _quality_columns(profile)
    invalid = {col: quality_by_column.get(col, {}).get(
                   "invalid_numeric_values", int((df[col].notna() & metrics[key].isna()).sum()))
               for key, col in (("quantity", quantity), ("price", price), ("revenue", revenue))
               if col is not None and key in metrics}
    for col, count in invalid.items():
        if count:
            interpretations.append(f"{col} contains {count:,} invalid numeric values; affected calculations exclude them.")
            next_steps.append(f"Review the invalid {col} entries before relying on totals.")
    return {"findings": findings, "evidence": evidence, "interpretations": interpretations[:4],
            "next_steps": next_steps[:2]}


def _price_group_summaries(prices, products):
    """Calculate per-product IQR fences and retain observed candidate prices."""
    values = pd.DataFrame({"price": prices, "product": products}).dropna()
    summaries = []
    for product, group in values.groupby("product", observed=True):
        p = group["price"].astype(float)
        q1, q3 = (float(v) for v in p.quantile([0.25, 0.75]))
        median = float(p.median())
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        candidates = p[(p < lower) | (p > upper)] if len(p) >= 10 else p.iloc[:0]
        counts = candidates.value_counts()
        examples = sorted(((float(value), int(count)) for value, count in counts.items()),
                          key=lambda item: abs(item[0] - median), reverse=True)[:3]
        summaries.append({"product": str(product), "n": len(p), "median": median, "q1": q1, "q3": q3,
                          "lower": lower, "upper": upper, "zero_iqr": q1 == q3,
                          "flagged": len(candidates),
                          "anomalies": [{"price": value, "count": count} for value, count in examples]})
    return summaries


def product_price_analysis(df, profile):
    """Describe prices and potential within-product deviations without asserting errors."""
    roles = _business_roles(profile)
    if "price" not in roles:
        return {"price_analysis_error": "Please identify the unit-price column to review."}
    raw = df[roles["price"]]
    cleaned = _clean(raw, "numerical")
    invalid_mask = raw.notna() & cleaned.isna()
    headers = raw.astype("string").str.strip().str.casefold().eq(str(roles["price"]).casefold()).fillna(False)
    nonpositive_mask = (cleaned <= 0).fillna(False)
    quality_by_column = _quality_columns(profile)
    price_quality = quality_by_column.get(roles["price"])
    invalid = (int(price_quality["invalid_numeric_values"]) if price_quality is not None
               else int(invalid_mask.sum()))
    nonpositive = int(nonpositive_mask.sum())
    positive = cleaned[cleaned > 0].dropna().astype(float)
    groups = _price_group_summaries(positive, df[roles["product"]]) if "product" in roles else []
    quality_groups = []
    if "product" in roles:
        quality = pd.DataFrame({"product": df[roles["product"]], "invalid": (invalid_mask & ~headers).astype(int),
                                "nonpositive": nonpositive_mask.astype(int)})
        for name, counts in quality.groupby("product", observed=True)[["invalid", "nonpositive"]].sum().iterrows():
            if counts.sum():
                quality_groups.append({"product": str(name), "invalid": int(counts["invalid"]),
                                       "nonpositive": int(counts["nonpositive"])})
    ingestion_quality = profile.get("ingestion_quality") or {}
    missing = int(price_quality["missing_values"]) if price_quality is not None else int(raw.isna().sum())
    repeated_headers = int(ingestion_quality.get("repeated_header_rows", headers.sum()))
    return {"price_analysis": {"n": len(positive), "missing": missing, "invalid": invalid,
            "nonpositive": nonpositive, "repeated_headers": repeated_headers,
            "empty_rows": int(ingestion_quality.get("completely_empty_rows", 0)),
            "quality_groups": quality_groups,
            "groups": groups, "product_available": "product" in roles,
            "median": float(positive.median()) if len(positive) else None,
            "min": float(positive.min()) if len(positive) else None,
            "max": float(positive.max()) if len(positive) else None,
            "q1": float(positive.quantile(0.25)) if len(positive) else None,
            "q3": float(positive.quantile(0.75)) if len(positive) else None}}


def _product_outlier_review(df, profile):
    roles = _business_roles(profile)
    if not roles.get("product") or not roles.get("price"):
        return None
    prices = _clean(df[roles["price"]], "numerical")
    summaries = _price_group_summaries(prices, df[roles["product"]])
    eligible = [g for g in summaries if g["n"] >= 10 and not g["zero_iqr"]]
    flagged = sum(g["flagged"] for g in eligible)
    covered = sum(g["n"] for g in eligible)
    groups = len(eligible)
    zero_iqr = sum(g["n"] >= 10 and g["zero_iqr"] for g in summaries)
    if not groups:
        return {"findings": [("No product groups had at least 10 valid prices and a nonzero interquartile range. "
                              f"{zero_iqr:,} sufficiently sized groups had zero interquartile range.")],
                "evidence": [], "interpretations": [("A pooled price threshold may mix different products. "
                                                   "Zero interquartile range does not establish an error.")], "next_steps": []}
    return {"findings": [(f"{flagged:,} of {covered:,} prices fall outside their product's 1.5×IQR fences "
                          f"across {groups:,} eligible product groups.")],
            "evidence": [{"method": "within_product_iqr", "flagged": flagged, "n": covered, "groups": groups}],
            "interpretations": [("These values are unusual within their product group. They may reflect legitimate "
                                 "variation or data-entry issues; the fences cannot distinguish them.")],
            "next_steps": ["Check flagged prices against source records or product pricing rules before changing data."]
            if flagged else []}


def dataset_insights(df, profile, question=""):
    """Prefer business findings when roles are clear, otherwise describe the profile."""
    if is_price_anomaly_question(question):
        return product_price_analysis(df, profile)
    if is_product_revenue_question(question):
        return product_revenue_analysis(df, profile, question)
    if is_total_revenue_question(question):
        return total_revenue_analysis(df, profile)
    if re.search(r"\b(outliers|unusual values)\b", question, re.IGNORECASE):
        review = _product_outlier_review(df, profile)
        if review:
            return review
    return _business_insights(df, profile) or _profile_insights(df, profile)


def format_insights(result):
    if "total_revenue_error" in result:
        return result["total_revenue_error"]
    if "total_revenue" in result:
        total = result["total_revenue"]
        measure = "estimated line revenue" if total["estimated"] else "recorded revenue"
        if total["estimated"]:
            method = (f"Method: sum of {total['columns'][0]} × {total['columns'][1]} across "
                      f"{total['valid_rows']:,} valid rows; values are in the dataset's price units.")
        else:
            method = (f"Method: sum of {total['columns'][0]} across "
                      f"{total['valid_rows']:,} valid rows.")
        lines = [
            f"### Total {measure.title()}",
            f"Total: {_business_number(total['value'])}.",
            method,
        ]
        if total["excluded_rows"]:
            lines.append(f"Excluded {total['excluded_rows']:,} rows with missing or invalid revenue inputs.")
        lines.extend(_ingestion_quality_lines(result.get("ingestion_quality")))
        return "\n".join(lines)
    if "price_analysis_error" in result:
        return result["price_analysis_error"]
    if "price_analysis" in result:
        return _format_price_analysis(result["price_analysis"])
    if "product_revenue_error" in result:
        return result["product_revenue_error"]
    if "product_revenue" in result:
        ranking = result["product_revenue"]
        label = "estimated line revenue" if ranking["estimated"] else "recorded revenue"
        total = ranking["categorized_total"]
        lines = [f"### Products by {label}",
                 (f"Denominator: {_business_number(total)} in categorized {label}, summed over valid revenue "
                  "records with a nonmissing product.")]
        lines.extend(_ingestion_quality_lines(result.get("ingestion_quality")))
        if not math.isclose(ranking["all_valid_total"], total):
            lines.append(f"All valid records total {_business_number(ranking['all_valid_total'])}, "
                         "including records without a product.")
        for row in ranking["products"]:
            share = f" ({row['share']:.1%} of categorized revenue)" if row["share"] is not None else ""
            lines.append(f"- {row['product']}: {_business_number(row['revenue'])}{share}.")
        if ranking["selected_count"] > len(ranking["products"]):
            lines.append(f"Showing the first {len(ranking['products'])} of {ranking['selected_count']} selected products.")
        if ranking["top_share"] is not None:
            lines.append(f"The top {ranking['top_count']} products contribute {_business_number(ranking['top_three_revenue'])}, "
                         f"or {ranking['top_share']:.1%} of categorized revenue.")
            if not math.isclose(ranking["all_valid_total"], total) and ranking["all_valid_total"] > 0:
                share = ranking["top_three_revenue"] / ranking["all_valid_total"]
                lines.append(f"Including uncategorized valid records, that is {share:.1%} of all valid revenue.")
            if ranking["explicit_top"] and ranking["selected_count"] != ranking["top_count"]:
                share = ranking["selected_revenue"] / total
                lines.append(f"The top {ranking['selected_count']} available products contribute "
                             f"{_business_number(ranking['selected_revenue'])}, or {share:.1%} of categorized revenue.")
        else:
            lines.append("Percentage shares are unavailable because categorized revenue is not positive.")
        return "\n".join(lines)
    findings = result["findings"]
    if not findings:
        return "No usable patterns were found in the available columns."
    if "interpretations" not in result:
        return "Key observations from the dataset\n" + "\n".join(f"- {finding}" for finding in findings)
    sections = [("Key Findings", findings), ("What This Means", result["interpretations"]),
                ("Recommended Next Steps", result["next_steps"])]
    return "\n\n".join(f"### {title}\n" + "\n".join(f"- {line}" for line in lines)
                       for title, lines in sections if lines)


def _format_price_analysis(result):
    lines = ["### Price distribution"]
    if result["n"]:
        lines.append(f"Across {result['n']:,} positive valid prices, the median is {_business_number(result['median'])}, "
                     f"the middle 50% spans {_business_number(result['q1'])}–{_business_number(result['q3'])}, "
                     f"and the range is {_business_number(result['min'])}–{_business_number(result['max'])}.")
    else:
        lines.append("No positive valid prices are available for a distribution summary.")
    lines.append(f"Excluded {result['invalid']:,} invalid or nonfinite, {result['nonpositive']:,} nonpositive, "
                 f"and {result['missing']:,} missing prices from this summary.")
    if result["repeated_headers"]:
        lines.append(f"Ingestion excluded {result['repeated_headers']:,} repeated header rows as structural records.")
    if result.get("empty_rows"):
        lines.append(f"Ingestion excluded {result['empty_rows']:,} completely empty rows as structural records.")
    groups = result["groups"]
    if not result["product_available"]:
        lines.append("Product information is unavailable, so within-product comparisons cannot be made.")
        return "\n".join(lines)
    if groups:
        lines.append("\n### Typically expensive products")
        for group in sorted(groups, key=lambda g: g["median"], reverse=True)[:3]:
            lines.append(f"- {group['product']} has median price {_business_number(group['median'])} "
                         f"(n={group['n']:,}, middle 50% {_business_number(group['q1'])}–"
                         f"{_business_number(group['q3'])}).")
        lines.append("A high typical price compared with another product is not itself evidence of an error.")
    lines.append("\n### Potential within-product anomalies")
    eligible = [g for g in groups if g["n"] >= 10]
    flagged = sorted((g for g in eligible if g["flagged"]), key=lambda g: g["flagged"], reverse=True)
    lines.append(f"Compared {len(eligible):,} product groups with at least 10 positive valid prices using "
                 "1.5×IQR fences around each product's middle 50%.")
    for group in flagged[:8]:
        examples = ", ".join(f"{_business_number(a['price'])} ({a['count']} record(s))" for a in group["anomalies"])
        caveat = " The IQR is zero, so the fence has no spread." if group["zero_iqr"] else ""
        lines.append(f"- {group['product']} (n={group['n']:,}, median {_business_number(group['median'])}) "
                     f"has {group['flagged']:,} values outside {_business_number(group['lower'])}–"
                     f"{_business_number(group['upper'])}. Examples are {examples}.{caveat}")
    if len(flagged) > 8:
        lines.append(f"{len(flagged) - 8:,} additional groups have candidates.")
    if not flagged:
        lines.append("No prices exceeded these within-product fences in eligible groups.")
    if len(groups) > len(eligible):
        lines.append(f"{len(groups) - len(eligible):,} groups had fewer than 10 prices and were not screened.")
    if result["quality_groups"]:
        lines.append("\n### Data-quality checks")
        for group in result["quality_groups"][:5]:
            lines.append(f"- {group['product']}: {group['invalid']:,} invalid or nonfinite, "
                         f"{group['nonpositive']:,} nonpositive prices.")
        if len(result["quality_groups"]) > 5:
            lines.append(f"{len(result['quality_groups']) - 5:,} additional products have flagged records.")
    lines.append("\n### Interpretation")
    lines.append("Statistical candidates are not confirmed errors. Price differences can reflect legitimate "
                 "variation, discounts or data-entry issues. Check source records and pricing rules before "
                 "classifying or changing values. Nonpositive prices may also reflect returns or free items.")
    return "\n".join(lines)


def _ingestion_quality_lines(quality):
    """Describe structural exclusions and cell parse failures as separate evidence."""
    if not quality:
        return []
    lines = []
    empty_rows = quality.get("completely_empty_rows", 0)
    repeated_headers = quality.get("repeated_header_rows", 0)
    if empty_rows or repeated_headers:
        lines.append(
            f"Ingestion excluded {empty_rows:,} completely empty rows and "
            f"{repeated_headers:,} exact repeated header rows."
        )
    for item in quality.get("columns", []):
        invalid = item.get("invalid_numeric_values", 0) + item.get("invalid_date_values", 0)
        if invalid:
            lines.append(
                f"{item['column']} has {item.get('missing_values', 0):,} missing and {invalid:,} invalid "
                "typed values; invalid values are excluded from calculations."
            )
    return lines
