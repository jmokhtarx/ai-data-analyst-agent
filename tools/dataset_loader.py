"""Load, normalize, profile, and retain data-quality evidence for tabular files.

Ingestion removes only fully empty records and records that exactly repeat
every column label. Numeric/date columns are converted once; invalid cells
become missing in the analysis frame and remain traceable in quality evidence.
The unmodified parsed frame is retained as a source snapshot.
"""

import csv
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Number of values inspected when guessing a column's type.
TYPE_SAMPLE_SIZE = 1000
DEFAULT_MAX_UPLOAD_MB = 200
MAX_UPLOAD_MB_ENV = "DATASET_MAX_UPLOAD_MB"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_MIB = 1024 * 1024


@dataclass(frozen=True)
class ExcludedDatasetRow:
    """A structurally excluded data record; record numbers start after the header."""

    source_record_number: int
    reason: str


@dataclass(frozen=True)
class ColumnQualityEvidence:
    """Cell-quality counts for retained records in one source column."""

    column: str
    missing_values: int
    invalid_numeric_values: int = 0
    invalid_date_values: int = 0


@dataclass(frozen=True)
class DatasetQualityEvidence:
    """Ingestion counts with exclusive row exclusions and separate cell counts.

    ``valid_data_rows`` means records retained for analysis after structural
    exclusions; it does not mean every retained cell passed type conversion.
    Missing/invalid cell counts apply only to those retained records.
    """

    original_row_count: int
    valid_data_rows: int
    completely_empty_rows: int
    repeated_header_rows: int
    columns: tuple[ColumnQualityEvidence, ...]
    excluded_rows: tuple[ExcludedDatasetRow, ...] = ()
    structural_problems: tuple[str, ...] = ()

    def summary(self) -> dict:
        """Return a small JSON-safe summary suitable for profiles and prompts."""
        return {
            "original_row_count": self.original_row_count,
            "valid_data_rows": self.valid_data_rows,
            "completely_empty_rows": self.completely_empty_rows,
            "repeated_header_rows": self.repeated_header_rows,
            "structural_problems": list(self.structural_problems),
            "columns": [
                {
                    "column": item.column,
                    "missing_values": item.missing_values,
                    "invalid_numeric_values": item.invalid_numeric_values,
                    "invalid_date_values": item.invalid_date_values,
                }
                for item in self.columns
            ],
        }


@dataclass(frozen=True)
class DatasetLoadResult:
    """Parsed source snapshot, canonical analysis frame, and quality evidence."""

    source_data: pd.DataFrame
    data: pd.DataFrame
    quality: DatasetQualityEvidence


class DatasetLoadError(ValueError):
    """Understandable, machine-classified input-file failure."""

    def __init__(self, message: str, *, code: str, structural_problems: tuple[str, ...] = (),
                 quality: DatasetQualityEvidence | None = None):
        super().__init__(message)
        self.code = code
        self.structural_problems = structural_problems
        self.quality = quality


def max_dataset_upload_size_bytes() -> int:
    """Read the configured upload cap in MiB (environment overrides project .env)."""
    if ENV_FILE.is_file():
        try:
            from dotenv import load_dotenv
        except ImportError:
            # Environment-only deployments remain usable without optional .env support.
            pass
        else:
            load_dotenv(ENV_FILE, override=False)

    raw_limit = os.environ.get(MAX_UPLOAD_MB_ENV, str(DEFAULT_MAX_UPLOAD_MB))
    try:
        limit_mb = int(raw_limit)
    except (TypeError, ValueError) as exc:
        raise DatasetLoadError(
            f"{MAX_UPLOAD_MB_ENV} must be a positive whole number of MiB.",
            code="invalid_upload_limit",
        ) from exc
    if limit_mb < 1:
        raise DatasetLoadError(
            f"{MAX_UPLOAD_MB_ENV} must be at least 1 MiB.",
            code="invalid_upload_limit",
        )
    return limit_mb * _MIB


def validate_dataset_upload_size(size_bytes: int, file_name: str = "dataset") -> None:
    """Reject an upload using its actual byte count before parsing or copying it."""
    if type(size_bytes) is not int or size_bytes < 0:
        raise ValueError("Upload size must be a nonnegative integer byte count.")
    maximum = max_dataset_upload_size_bytes()
    if size_bytes > maximum:
        actual_mib = size_bytes / _MIB
        maximum_mib = maximum // _MIB
        raise DatasetLoadError(
            f"'{Path(file_name).name}' is {actual_mib:.1f} MiB; the configured limit is "
            f"{maximum_mib} MiB. Increase {MAX_UPLOAD_MB_ENV} or upload a smaller file.",
            code="upload_too_large",
        )


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert supported numeric text consistently; invalid/nonfinite values become NA.

    Commas and dollar signs are accepted for compatibility with the existing
    analysis paths. This helper is applied only to columns already classified
    as numerical, so arbitrary text columns are never converted.
    """
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
    else:
        cleaned = (
            series.astype("string")
            .str.replace(",", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.strip()
        )
        values = pd.to_numeric(cleaned, errors="coerce")
    return values.mask(values.isin([float("inf"), float("-inf")]))


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates to UTC, returning ``NaT`` for values that do not parse."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(series, errors="coerce", utc=True)
            if parsed.notna().mean() > 0.9:
                return parsed
        except (ValueError, TypeError, OverflowError):
            pass
        try:
            return pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
        except (ValueError, TypeError, OverflowError):
            return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")


def _read_source(path: Path, suffix: str) -> pd.DataFrame:
    try:
        if suffix == ".csv":
            _validate_csv_record_widths(path)
            # Keep blank records so they can be counted rather than silently skipped.
            return pd.read_csv(path, skip_blank_lines=False, on_bad_lines="error")
        if suffix in (".xlsx", ".xls"):
            with pd.ExcelFile(path) as workbook:
                if workbook.sheet_names:
                    header = workbook.parse(workbook.sheet_names[0], header=None, nrows=1)
                    if not header.empty:
                        _validate_unique_headers(header.iloc[0].tolist(), path.name)
                return workbook.parse(workbook.sheet_names[0]) if workbook.sheet_names else pd.DataFrame()
    except DatasetLoadError:
        raise
    except Exception as exc:
        raise DatasetLoadError(
            f"Could not parse dataset file: {exc}",
            code="malformed_file",
            structural_problems=(type(exc).__name__,),
        ) from exc
    raise DatasetLoadError(
        f"Unsupported file type: '{suffix}'. Supported: .csv, .xlsx, .xls",
        code="unsupported_format",
    )


def _validate_csv_record_widths(path: Path) -> None:
    """Reject short/long CSV records so they cannot masquerade as missing cells."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            records = csv.reader(source, strict=True)
            header = next(records, None)
            if header is None:
                raise DatasetLoadError("The CSV file is empty.", code="empty_dataset")
            _validate_unique_headers(header, path.name)
            expected = len(header)
            for record_number, row in enumerate(records, start=2):
                if not row:  # A physically blank line is counted as an empty record by pandas.
                    continue
                if len(row) != expected:
                    issue = f"record {record_number} has {len(row)} fields; expected {expected}"
                    raise DatasetLoadError(
                        f"Malformed CSV structure: {issue}.",
                        code="malformed_file",
                        structural_problems=(issue,),
                    )
    except DatasetLoadError:
        raise
    except (csv.Error, OSError, UnicodeError) as exc:
        issue = f"CSV structure could not be read ({type(exc).__name__})"
        raise DatasetLoadError(
            f"Malformed CSV structure: {issue}.",
            code="malformed_file",
            structural_problems=(issue,),
        ) from exc


def _validate_unique_headers(headers, source_name: str) -> None:
    """Reject exact duplicate source labels instead of accepting pandas' silent renaming."""
    seen = set()
    duplicates = []
    for header in headers:
        if pd.isna(header):
            continue
        key = (type(header).__name__, str(header))
        if key in seen and str(header) not in duplicates:
            duplicates.append(str(header))
        seen.add(key)
    if duplicates:
        labels = ", ".join(repr(item) for item in duplicates[:10])
        raise DatasetLoadError(
            f"Dataset '{Path(source_name).name}' has duplicate column name(s): {labels}. "
            "Rename the source columns so each is unique.",
            code="duplicate_columns",
            structural_problems=tuple(f"duplicate_column={item}" for item in duplicates),
        )


def _repeated_header_mask(df: pd.DataFrame) -> pd.Series:
    """Match only complete rows whose values exactly equal all column labels."""
    headers = tuple(str(column) for column in df.columns)
    if not headers:
        return pd.Series(False, index=df.index, dtype=bool)
    complete = df.notna().all(axis=1)
    exact = df.apply(lambda row: tuple(str(value) for value in row) == headers, axis=1)
    return complete & exact


def load_dataset_with_quality(file_path: str | Path) -> DatasetLoadResult:
    """Load CSV/XLSX and return canonical data plus explicit quality evidence.

    Column labels are preserved exactly as returned by pandas: no trimming,
    case folding, or renaming is performed. Only wholly empty rows and exact
    complete repeated-header rows are excluded. Invalid typed cells are
    converted to missing in ``data`` but counted separately in ``quality``;
    the parsed pre-normalization frame remains available in ``source_data``.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        validate_dataset_upload_size(path.stat().st_size, path.name)
    except OSError as exc:
        raise DatasetLoadError(
            "The dataset file could not be inspected before parsing.",
            code="unreadable_file",
            structural_problems=(type(exc).__name__,),
        ) from exc

    suffix = path.suffix.lower()
    if suffix not in (".csv", ".xlsx", ".xls"):
        raise DatasetLoadError(
            f"Unsupported file type: '{suffix}'. Supported: .csv, .xlsx, .xls",
            code="unsupported_format",
        )
    source = _read_source(path, suffix)
    if len(source.columns) == 0:
        raise DatasetLoadError("The dataset has no columns.", code="empty_dataset")

    empty_mask = source.isna().all(axis=1)
    repeated_mask = _repeated_header_mask(source) & ~empty_mask
    excluded_mask = empty_mask | repeated_mask
    # Keep the parsed source frame intact as the returned snapshot. Build only
    # one owned canonical frame instead of retaining both a filtered snapshot
    # and a second canonical copy during ingestion.
    canonical = source.loc[~excluded_mask].copy(deep=True)
    column_quality = []
    for column in source.columns:
        raw = source.loc[~excluded_mask, column]
        kind = detect_column_type(raw)
        invalid_numeric = 0
        invalid_date = 0
        if kind == "numerical":
            parsed = coerce_numeric(raw)
            invalid_numeric = int((raw.notna() & parsed.isna()).sum())
            canonical[column] = parsed
        elif kind == "datetime":
            parsed = parse_dates(raw)
            invalid_date = int((raw.notna() & parsed.isna()).sum())
            canonical[column] = parsed
        column_quality.append(ColumnQualityEvidence(
            column=str(column),
            missing_values=int(raw.isna().sum()),
            invalid_numeric_values=invalid_numeric,
            invalid_date_values=invalid_date,
        ))

    empty_positions = set(source.index[empty_mask])
    excluded_rows = tuple(
        ExcludedDatasetRow(
            source_record_number=int(position) + 1,
            reason="completely_empty" if position in empty_positions else "repeated_header",
        )
        for position in source.index[excluded_mask]
    )
    quality = DatasetQualityEvidence(
        original_row_count=len(source),
        valid_data_rows=len(canonical),
        completely_empty_rows=int(empty_mask.sum()),
        repeated_header_rows=int(repeated_mask.sum()),
        columns=tuple(column_quality),
        excluded_rows=excluded_rows,
    )
    if canonical.empty:
        raise DatasetLoadError(
            "The file contains no data rows after excluding empty and repeated-header records.",
            code="empty_dataset",
            structural_problems=(
                f"completely_empty_rows={quality.completely_empty_rows}",
                f"repeated_header_rows={quality.repeated_header_rows}",
            ),
            quality=quality,
        )
    return DatasetLoadResult(source, canonical, quality)


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Backward-compatible DataFrame loader returning the canonical analysis frame.

    Call :func:`load_dataset_with_quality` when source snapshots or ingestion
    evidence are needed. The return type remains ``DataFrame``; unlike the old
    loader, structural rows are excluded and typed invalid cells are ``NA``.
    """
    return load_dataset_with_quality(file_path).data


def detect_column_type(series: pd.Series) -> str:
    """Detect numerical, datetime, categorical, text, or unknown logical type."""
    non_null = series.dropna()
    if non_null.empty:
        return "unknown"
    if pd.api.types.is_numeric_dtype(non_null):
        return "numerical"
    if pd.api.types.is_datetime64_any_dtype(non_null):
        return "datetime"

    sample = non_null.sample(TYPE_SAMPLE_SIZE, random_state=0) if len(non_null) > TYPE_SAMPLE_SIZE else non_null
    numeric_rate = coerce_numeric(sample).notna().mean()
    if numeric_rate > 0.9:
        return "numerical"
    if parse_dates(sample).notna().mean() > 0.9:
        return "datetime"
    unique_ratio = non_null.nunique() / len(non_null)
    if unique_ratio <= 0.5 or non_null.nunique() <= 20:
        return "categorical"
    return "text"


def profile_dataset(df: pd.DataFrame, quality: DatasetQualityEvidence | None = None) -> dict:
    """Return the legacy profile shape, backed by the reusable typed profiler."""
    from tools.data_profiling import profile_dataframe

    return profile_dataframe(df, ingestion=quality).to_legacy_dict(quality)
