"""
chart_tools.py

Step 34 of the AI Data Analyst Agent project.

find_column() is now a public function (renamed from _find_column) so
app.py can use it to sanity-check the planner's column/chart-type choice
before drawing anything - specifically, catching cases where the LLM
picks "bar" for two numerical columns (which should be a scatter plot
instead), regardless of how the prompt is worded.

Supports 6 chart types: bar, line, histogram, scatter, pie, heatmap
(correlation grid across all numeric columns).
"""

import uuid
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

CHARTS_DIR = Path(__file__).resolve().parent.parent / "charts"

MAX_BAR_CATEGORIES = 12
MAX_LINE_POINTS = 60
MAX_PIE_CATEGORIES = 8
MAX_SCATTER_POINTS = 2000

PRIMARY_COLOR = "#087F8C"
SECONDARY_COLOR = "#4169A1"
HIGHLIGHT_COLOR = "#D97706"
NEGATIVE_COLOR = "#B45350"
POSITIVE_COLOR = "#287D59"
COLOR_PALETTE = [PRIMARY_COLOR, SECONDARY_COLOR, "#725A91", POSITIVE_COLOR,
                 "#A85D23", "#65758A", "#98586E", "#536E4B", "#77583E"]
GRID_COLOR = "#DDE3E8"
TEXT_COLOR = "#17212B"
MUTED_COLOR = "#526170"
BG_COLOR = "#FFFFFF"
CORRELATION_COLORS = LinearSegmentedColormap.from_list(
    "bi_correlation", [NEGATIVE_COLOR, "#F5F7F9", SECONDARY_COLOR]
)

ID_NAME_HINTS = ("id", "code", "number", "no", "index", "key")


def _apply_base_style(fig, ax):
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelsize=10, length=0, pad=5)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)


def find_column(df: pd.DataFrame, requested):
    """
    Find the best matching column for a requested name, forgiving case
    differences and minor typos/partial names. Returns None if nothing
    reasonable is found. Public so app.py can use it for validation.
    """
    if requested is None:
        return None
    if isinstance(requested, str) and not requested.strip():
        return None
    if requested in df.columns:
        return requested
    needle = str(requested).lower()
    exact = [col for col in df.columns if str(col).lower() == needle]
    matches = exact or [col for col in df.columns if needle in str(col).lower() or str(col).lower() in needle]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous column {requested!r}. Matching columns: {', '.join(map(str, matches))}.")
    if matches:
        return matches[0]
    return None


def select_chart_type(df: pd.DataFrame, question: str = "", x_column=None, y_column=None,
                      requested_type: str | None = None) -> str:
    """Choose a safe chart type from explicit intent and resolved column kinds."""
    valid_types = {"bar", "line", "histogram", "scatter", "pie", "heatmap"}
    if isinstance(requested_type, str) and requested_type in valid_types:
        x = find_column(df, x_column)
        y = find_column(df, y_column)
        if requested_type == "bar" and x is not None and y is not None and all(
            _chart_column_kind(df, col) == "numerical" for col in (x, y)
        ):
            return "scatter"
        return requested_type

    text = str(question).casefold()
    if any(word in text for word in ("heatmap", "correlation matrix", "all numeric", "all the numbers")):
        return "heatmap"

    x = find_column(df, x_column)
    y = find_column(df, y_column)
    x_kind = _chart_column_kind(df, x) if x is not None else None
    y_kind = _chart_column_kind(df, y) if y is not None else None
    numeric_count = len(_get_numeric_columns(df))

    if any(word in text for word in ("relationship", "correlat", " versus ", " vs ")) and numeric_count >= 2:
        return "scatter" if x is not None and y is not None else "heatmap"
    if (any(word in text for word in ("share", "proportion", "percentage", "percent of"))
            and (x_kind == "categorical"
                 or (x is None and any(_chart_column_kind(df, col) == "categorical" for col in df.columns)))):
        return "pie"
    if any(word in text for word in ("trend", "over time", "by date", "monthly", "daily", "weekly", "yearly")):
        return "line"
    if any(word in text for word in ("distribution", "spread", "frequency")):
        if x_kind == "categorical":
            return "bar"
        if x is not None or numeric_count:
            return "histogram"
    if x_kind == "datetime":
        return "line"
    if x_kind == "categorical" and y_kind == "numerical":
        return "bar"
    if x_kind == "numerical" and y_kind == "numerical":
        return "scatter"
    if x_kind == "numerical" or (x is None and numeric_count):
        return "histogram"
    return "bar"


def _chart_column_kind(df: pd.DataFrame, column) -> str:
    from tools.dataset_loader import detect_column_type
    kind = detect_column_type(df[column])
    return "categorical" if kind == "text" else kind


def _number_format(values: pd.Series) -> str:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if numeric.size and np.allclose(numeric, np.round(numeric), rtol=0, atol=1e-9):
        return "{x:,.0f}"
    return "{x:,.2f}"


def _safe_file_component(value, fallback: str, directory: Path, extension: str) -> str:
    component = "".join(char if char.isalnum() else "_" for char in str(value)).strip("_")
    # Leave room for a UUID and extension while staying below Windows' legacy
    # MAX_PATH boundary, including long pytest and user-selected output roots.
    budget = max(8, min(80, 230 - len(str(directory)) - len(extension) - 10))
    return (component or fallback)[:budget].rstrip("_") or fallback


def _save_figure(fig, output_path: Path) -> None:
    """Save a chart and always release its figure, removing failed partial output."""
    try:
        fig.savefig(output_path, dpi=140, facecolor=BG_COLOR)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)


def _resolve_column(df: pd.DataFrame, requested, kind: str):
    if requested is None:
        return _pick_default_column(df, kind)
    column = find_column(df, requested)
    if column is None:
        raise ValueError(f"Column {requested!r} was not found. Available columns: {', '.join(map(str, df.columns))}.")
    return column


def _looks_like_id_column(df: pd.DataFrame, col: str) -> bool:
    name_lower = col.lower()
    if any(hint in name_lower for hint in ID_NAME_HINTS):
        return True
    non_null = df[col].dropna()
    if len(non_null) == 0:
        return False
    uniqueness_ratio = non_null.nunique() / len(non_null)
    return uniqueness_ratio > 0.9


def _coerce_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _validated_numeric(df: pd.DataFrame, column) -> pd.Series:
    if column is None:
        raise ValueError("No numeric column found. Specify a column containing numbers.")
    values = _coerce_numeric(df[column])
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"Column {column!r} contains infinite values. Remove inf and -inf before plotting.")
    if values.notna().sum() == 0:
        raise ValueError(f"Column {column!r} has no usable numeric values. Select a numeric column.")
    dropped = int(values.isna().sum())
    if dropped:
        warnings.warn(f"Ignoring {dropped} missing or nonnumeric values in column {column!r}.", UserWarning, stacklevel=2)
    return values


def _pick_default_column(df: pd.DataFrame, kind: str):
    from tools.dataset_loader import detect_column_type
    candidates = []
    for col in df.columns:
        col_type = detect_column_type(df[col])
        if kind == "any" or col_type == kind:
            candidates.append(col)
    if not candidates:
        return df.columns[0] if kind != "numerical" and len(df.columns) else None
    non_id_candidates = [c for c in candidates if not _looks_like_id_column(df, c)]
    return non_id_candidates[0] if non_id_candidates else candidates[0]


def _get_numeric_columns(df: pd.DataFrame, exclude_ids: bool = True) -> list:
    """Return all columns that are genuinely numeric (coercible), skipping ID-like ones."""
    from tools.dataset_loader import detect_column_type
    result = []
    for col in df.columns:
        if detect_column_type(df[col]) == "numerical":
            if exclude_ids and _looks_like_id_column(df, col):
                continue
            result.append(col)
    return result


def _limit_categories(grouped: pd.Series, max_categories: int) -> pd.Series:
    if len(grouped) <= max_categories:
        return grouped
    top = grouped.iloc[:max_categories]
    other_sum = grouped.iloc[max_categories:].sum()
    if "Other" in top.index:
        other_sum += top.loc["Other"]
        top = top.drop(index="Other")
    top = pd.concat([top, pd.Series({"Other": other_sum})])
    return top


def _resample_line_data(plot_df: pd.DataFrame, x_col: str, y_col: str, max_points: int = MAX_LINE_POINTS) -> pd.DataFrame:
    if len(plot_df) <= max_points:
        return plot_df.groupby(x_col, as_index=False)[y_col].sum()
    span_days = (plot_df[x_col].max() - plot_df[x_col].min()).days or 1
    bucket_days = max(1, span_days // max_points)
    plot_df = plot_df.set_index(x_col)
    resampled = plot_df[y_col].resample(f"{bucket_days}D").sum().reset_index()
    return resampled


def create_chart(
    df: pd.DataFrame,
    chart_type: str = "bar",
    x_column=None,
    y_column=None,
    title=None,
    filename=None,
) -> dict:
    """
    Create a chart from the dataset and save it as a PNG file.

    Supported chart_type values: "bar", "line", "histogram", "scatter",
    "pie", "heatmap". Heatmap ignores x_column/y_column and instead
    uses every numeric column in the dataset (excluding ID-like ones)
    to build a correlation grid.

    Returns
    -------
    dict
        {"path": str, "chart_type": str, "x_column": str or None, "y_column": str or None}
    """
    valid_types = ("bar", "line", "histogram", "scatter", "pie", "heatmap")
    if chart_type not in valid_types:
        chart_type = "bar"

    if df.empty:
        raise ValueError("Cannot plot an empty dataset. Provide a dataset with rows and columns.")

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Heatmap is a special case: no single x/y, uses all numeric columns ---
    if chart_type == "heatmap":
        numeric_cols = _get_numeric_columns(df)
        if len(numeric_cols) < 2:
            raise ValueError("Need at least two numeric columns to build a correlation heatmap.")

        numeric_df = df[numeric_cols].apply(_coerce_numeric)
        corr = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(7 + 0.4 * len(numeric_cols), 6 + 0.4 * len(numeric_cols)), dpi=140)
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        im = ax.imshow(np.ma.masked_invalid(corr.values), cmap=CORRELATION_COLORS, vmin=-1, vmax=1)
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=40, ha="right", color=TEXT_COLOR, fontsize=9)
        ax.set_yticklabels(numeric_cols, color=TEXT_COLOR, fontsize=9)

        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                value = corr.values[i, j]
                if not np.isfinite(value):
                    label, text_color = "—", MUTED_COLOR
                else:
                    label = f"{value:.2f}"
                    red, green, blue, _ = CORRELATION_COLORS((value + 1) / 2)
                    text_color = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.48 else TEXT_COLOR
                ax.text(j, i, label, ha="center", va="center", color=text_color, fontsize=10)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(colors=MUTED_COLOR, length=0)
        cbar.outline.set_visible(False)

        ax.set_title(title or "Correlation Heatmap", fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=16)
        fig.tight_layout()

        unique_suffix = uuid.uuid4().hex[:8]
        output_name = _safe_file_component(filename or "heatmap_correlation", "heatmap_correlation",
                                           CHARTS_DIR, ".png")
        output_path = CHARTS_DIR / f"{output_name}_{unique_suffix}.png"
        _save_figure(fig, output_path)

        return {"path": str(output_path), "chart_type": "heatmap", "x_column": None, "y_column": None}

    x_kind = "categorical" if chart_type in ("bar", "pie") else ("datetime" if chart_type == "line" else "numerical")
    if chart_type == "histogram":
        # Validate both explicit names, while giving X precedence.
        x = _resolve_column(df, x_column, "numerical") if x_column is not None else None
        y = _resolve_column(df, y_column, "numerical") if y_column is not None else None
        resolved_x = x if x is not None else (y if y is not None else _pick_default_column(df, "numerical"))
        resolved_y = None
    else:
        resolved_x = _resolve_column(df, x_column, x_kind)
        if (chart_type == "bar" and x_column is not None and y_column is None
                and resolved_x is not None and _chart_column_kind(df, resolved_x) == "categorical"):
            resolved_y = None
        else:
            resolved_y = _resolve_column(df, y_column, "numerical")

    if resolved_x is None:
        raise ValueError("Could not find any usable column for the x-axis.")

    count_mode = (
        chart_type == "bar" and x_column is not None and y_column is None
        and _chart_column_kind(df, resolved_x) == "categorical"
    )
    # Validate before allocating a figure. Plot only rows with usable paired data.
    df = df.copy()
    numeric_columns = [] if count_mode else ([resolved_x] if chart_type == "histogram" else [resolved_y])
    if chart_type == "scatter":
        if resolved_x == resolved_y:
            raise ValueError("Scatter charts require two distinct numeric columns.")
        numeric_columns.append(resolved_x)
    for column in numeric_columns:
        df[column] = _validated_numeric(df, column)
    required = [resolved_x] if chart_type == "histogram" or count_mode else [resolved_x, resolved_y]
    df = df.dropna(subset=required)
    if df.empty:
        raise ValueError("No rows have usable values for the selected columns. Choose columns with overlapping data.")
    if chart_type == "pie" and (df[resolved_y].lt(0).any() or df[resolved_y].sum() <= 0):
        raise ValueError("Pie charts require nonnegative values with a positive total. Try a bar chart.")

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)
    _apply_base_style(fig, ax)

    if chart_type == "bar":
        if resolved_y is None and not count_mode:
            raise ValueError("Could not find a numerical column to plot for a bar chart.")
        if count_mode:
            grouped = df[resolved_x].value_counts(dropna=True).sort_values(ascending=False)
            axis_label = "Records"
            value_format = "{x:,.0f}"
        else:
            y_values = _coerce_numeric(df[resolved_y])
            grouped = y_values.groupby(df[resolved_x]).sum().sort_values(ascending=False)
            axis_label = resolved_y
            value_format = _number_format(grouped)
        grouped = _limit_categories(grouped, MAX_BAR_CATEGORIES)

        horizontal = len(grouped) > 7 or any(len(str(label)) > 14 for label in grouped.index)
        if horizontal:
            bars = ax.barh(grouped.index.astype(str), grouped.values, color=PRIMARY_COLOR, height=0.65)
            ax.invert_yaxis()
            ax.grid(False, axis="y")
            ax.grid(axis="x", color=GRID_COLOR, linewidth=0.7)
            ax.set_ylabel(resolved_x)
            ax.set_xlabel(axis_label)
            ax.xaxis.set_major_formatter(mticker.StrMethodFormatter(value_format))
            ax.bar_label(bars, labels=[f"{v:,.2f}" if value_format.endswith(".2f}") else f"{v:,.0f}"
                                       for v in grouped.values],
                         padding=4, fontsize=9, color=TEXT_COLOR)
            ax.margins(x=0.16)
        else:
            bars = ax.bar(grouped.index.astype(str), grouped.values, color=PRIMARY_COLOR, width=0.65)
            ax.bar_label(bars, labels=[f"{v:,.2f}" if value_format.endswith(".2f}") else f"{v:,.0f}"
                                       for v in grouped.values],
                         padding=4, fontsize=9, color=TEXT_COLOR)
            ax.set_xlabel(resolved_x)
            ax.set_ylabel(axis_label)
            ax.yaxis.set_major_formatter(mticker.StrMethodFormatter(value_format))
            ax.margins(y=0.15)

    elif chart_type == "line":
        if resolved_y is None:
            raise ValueError("Could not find a numerical column to plot for a line chart.")
        plot_df = df[[resolved_x, resolved_y]].copy()
        plot_df[resolved_y] = _coerce_numeric(plot_df[resolved_y])
        parsed_x = pd.to_datetime(plot_df[resolved_x], errors="coerce", format="mixed")
        if parsed_x.notna().mean() > 0.9:
            plot_df[resolved_x] = parsed_x
            plot_df = plot_df.dropna(subset=[resolved_x]).sort_values(resolved_x)
            plot_df = _resample_line_data(plot_df, resolved_x, resolved_y)
        else:
            plot_df = plot_df.groupby(resolved_x, as_index=False)[resolved_y].sum()
        ax.plot(plot_df[resolved_x], plot_df[resolved_y], marker="o" if len(plot_df) <= 20 else None,
                markersize=4, linewidth=2.2, color=PRIMARY_COLOR)
        ax.set_xlabel(resolved_x)
        ax.set_ylabel(resolved_y)
        y_format = _number_format(plot_df[resolved_y])
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter(y_format))
        if parsed_x.notna().mean() > 0.9:
            locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    elif chart_type == "histogram":
        target_col = resolved_x
        values = _coerce_numeric(df[target_col]).dropna()
        ax.hist(values, bins=min(20, max(5, len(values) // 5 or 5)), color=PRIMARY_COLOR, edgecolor=BG_COLOR, linewidth=1)
        ax.set_xlabel(target_col)
        ax.set_ylabel("Frequency")
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter(_number_format(values)))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        resolved_x = target_col
        resolved_y = None

    elif chart_type == "scatter":
        if resolved_y is None:
            raise ValueError("Could not find a second numerical column to plot for a scatter chart.")
        x_vals = _coerce_numeric(df[resolved_x])
        y_vals = _coerce_numeric(df[resolved_y])
        plot_df = pd.DataFrame({resolved_x: x_vals, resolved_y: y_vals}).dropna()
        if len(plot_df) > MAX_SCATTER_POINTS:
            plot_df = plot_df.sample(MAX_SCATTER_POINTS, random_state=42)
        ax.scatter(plot_df[resolved_x], plot_df[resolved_y], color=PRIMARY_COLOR,
                   alpha=0.35 if len(plot_df) > 200 else 0.75, s=18, edgecolors="none")
        ax.set_xlabel(resolved_x)
        ax.set_ylabel(resolved_y)
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter(_number_format(plot_df[resolved_x])))
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter(_number_format(plot_df[resolved_y])))

    elif chart_type == "pie":
        if resolved_y is None:
            raise ValueError("Could not find a numerical column to plot for a pie chart.")
        y_values = _coerce_numeric(df[resolved_y])
        grouped = y_values.groupby(df[resolved_x]).sum().sort_values(ascending=False)
        grouped = _limit_categories(grouped, MAX_PIE_CATEGORIES)
        colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(grouped))]
        wedges, _, autotexts = ax.pie(
            grouped.values, labels=None, autopct="%1.1f%%",
            colors=colors, startangle=90, wedgeprops={"edgecolor": BG_COLOR, "linewidth": 1.5},
            textprops={"color": TEXT_COLOR, "fontsize": 10},
        )
        ax.legend(wedges, grouped.index.astype(str), title=resolved_x, loc="center left",
                  bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9, title_fontsize=10)
        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontweight("bold")
        ax.set_facecolor(BG_COLOR)
        ax.set_aspect("equal")

    if chart_type != "pie":
        ax.set_title(
            title or (f"Record count by {resolved_x}" if count_mode else
                      f"{resolved_y} by {resolved_x}" if resolved_y and chart_type != "histogram" else
                      f"Distribution of {resolved_x}"),
            fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=16,
        )
    else:
        ax.set_title(title or f"{resolved_y} share by {resolved_x}", fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=16)

    if chart_type == "pie":
        fig.tight_layout(rect=(0, 0, 0.72, 1))
    else:
        fig.tight_layout()

    unique_suffix = uuid.uuid4().hex[:8]
    output_name = _safe_file_component(filename or f"{chart_type}_{resolved_x}" + (
        f"_{resolved_y}" if resolved_y and chart_type != "histogram" else ""
    ), chart_type, CHARTS_DIR, ".png")
    output_path = CHARTS_DIR / f"{output_name}_{unique_suffix}.png"
    _save_figure(fig, output_path)

    return {
        "path": str(output_path),
        "chart_type": chart_type,
        "x_column": resolved_x,
        "y_column": resolved_y,
    }
