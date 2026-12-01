use std::collections::{BTreeMap, HashSet};
#[cfg(feature = "csv")]
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use chrono::Duration;
use clap::Args;
use serde::Deserialize;

#[cfg(feature = "csv")]
use crate::csv_input;
use crate::database::{ConfigFile, DatabaseSource};
use crate::series::{Aggregation, FillMethod, RawSeries, parse_duration};

#[derive(Clone, Debug, Args)]
/// Shared defaults for resolving and loading target and covariate sources.
pub struct SourceOptions {
    /// TOML file with connection and named series settings.
    #[arg(long = "config")]
    pub config_path: Option<PathBuf>,
    /// Default connection name for database series.
    #[arg(long)]
    pub connection: Option<String>,
    /// Default time column for targets and covariates.
    #[arg(long)]
    pub time_column: Option<String>,
    /// Default value column for targets and covariates.
    #[arg(long)]
    pub value_column: Option<String>,
    /// Inclusive start of a timestamped input window (RFC 3339).
    #[arg(long)]
    pub from: Option<String>,
    /// Exclusive end of a timestamped input window (RFC 3339).
    #[arg(long)]
    pub to: Option<String>,
    /// Grid interval for timestamped sources (e.g. 30s, 5m, 1h).
    #[arg(long)]
    pub step: Option<String>,
    /// Timezone for `time:` features: an IANA name (e.g. Europe/Berlin) or 'local' for the system zone; defaults to UTC.
    #[arg(long)]
    pub timezone: Option<String>,
    /// Default gap fill rule for targets and covariates.
    #[arg(long, value_enum)]
    pub fill: Option<FillMethod>,
    /// Maximum contiguous gap to fill (duration for timestamped sources, steps for row-indexed CSV).
    #[arg(long = "max-fill-gap")]
    pub max_fill_gap: Option<String>,
}

impl SourceOptions {
    /// Returns the names of required database input options that are missing.
    pub fn missing_db_options(&self, has_values: bool) -> Vec<&'static str> {
        let mut missing = [
            (self.config_path.is_none(), "--config"),
            (!has_values, "--value"),
        ]
        .into_iter()
        .filter_map(|(missing, flag)| missing.then_some(flag))
        .collect::<Vec<_>>();
        missing.extend(self.missing_window_options());
        missing
    }

    /// Returns the names of missing timestamp window options.
    pub fn missing_window_options(&self) -> Vec<&'static str> {
        [
            (self.from.is_none(), "--from"),
            (self.to.is_none(), "--to"),
            (self.step.is_none(), "--step"),
        ]
        .into_iter()
        .filter_map(|(missing, flag)| missing.then_some(flag))
        .collect()
    }
}

fn parse_query_interval(input: &str) -> Result<Duration> {
    let duration = parse_duration(input, "query_interval")?;
    Duration::from_std(duration).context("query_interval exceeds the supported duration")
}

/// A typed filter value for database series. TOML integers, floats, and
/// booleans keep their type so the query can bind them as native database
/// values instead of comparing stringified text. Non-finite floats
/// (`nan`, `inf`) are rejected because they cannot be bound as a JSON
/// number and would silently match nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum FilterValue {
    Text(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
}

impl<'de> Deserialize<'de> for FilterValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Text(String),
            Integer(i64),
            Float(f64),
            Boolean(bool),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Text(value) => Ok(FilterValue::Text(value)),
            Raw::Integer(value) => Ok(FilterValue::Integer(value)),
            Raw::Float(value) if value.is_finite() => Ok(FilterValue::Float(value)),
            Raw::Float(_) => Err(serde::de::Error::custom(
                "filter float values must be finite (nan/inf are not supported)",
            )),
            Raw::Boolean(value) => Ok(FilterValue::Boolean(value)),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeriesSpec {
    csv: Option<PathBuf>,
    headers: Option<bool>,
    connection: Option<String>,
    table: Option<String>,
    time_column: Option<String>,
    pub value_column: Option<String>,
    #[serde(default)]
    filters: BTreeMap<String, FilterValue>,
    #[serde(default)]
    pub aggregation: Option<Aggregation>,
    pub max_hold: Option<String>,
    pub fill: Option<FillMethod>,
    pub max_fill_gap: Option<String>,
    /// Maximum database query interval (e.g. 1d); defaults to the full
    /// window, shrinking on file limits. Database sources only.
    pub query_interval: Option<String>,
    /// Binds the series from the pipeline's data-source registry instead of
    /// a configured CSV or database source. Crate-internal: `SeriesSpec`
    /// itself is not exported from the crate root.
    #[serde(default)]
    pub(crate) external: bool,
}

#[derive(Debug, Clone)]
/// A named series selection or an inline series definition.
pub struct SeriesArg {
    name: String,
    inline: Option<SeriesSpec>,
}

/// Parses a configured series name or an inline `name={...}` TOML definition.
pub fn parse_series_arg(value: &str) -> Result<SeriesArg, String> {
    let (name, inline) = value
        .split_once('=')
        .map_or((value.trim(), None), |(name, spec)| {
            (name.trim(), Some(spec.trim()))
        });
    if name.is_empty() {
        return Err("a series name is required".into());
    }
    let inline = inline
        .map(|definition| {
            let text = format!("series = {definition}");
            parse_inline(&text).map_err(|_| format!("invalid inline TOML for series {name:?}"))
        })
        .transpose()?;
    Ok(SeriesArg {
        name: name.into(),
        inline,
    })
}

fn parse_inline(text: &str) -> Result<SeriesSpec, toml::de::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct InlineSpec {
        series: SeriesSpec,
    }
    toml::from_str::<InlineSpec>(text).map(|entry| entry.series)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CsvSource {
    pub(crate) path: PathBuf,
    pub(crate) headers: bool,
    pub(crate) time_column: Option<String>,
    /// Value columns to load; empty selects all columns except time and exclusions.
    pub(crate) value_columns: Vec<String>,
    /// Columns owned by other selections sharing this file.
    pub(crate) exclude_columns: Vec<String>,
}

impl crate::series_source::SeriesSource for CsvSource {
    fn load(
        &self,
        window: crate::series_source::LoadWindow,
    ) -> std::result::Result<Vec<RawSeries>, crate::series_source::SeriesLoadError> {
        let window = match window {
            crate::series_source::LoadWindow::Window(window) => Some(window),
            crate::series_source::LoadWindow::Entire => None,
        };
        #[cfg(feature = "csv")]
        {
            let file = File::open(&self.path).map_err(|error| {
                crate::series_source::SeriesLoadError::Other(
                    format!("Failed to open {}: {error}", self.path.display()).into(),
                )
            })?;
            let exclude_columns = self
                .exclude_columns
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            csv_input::load_window(
                file,
                self.headers,
                self.time_column.as_deref(),
                &self.value_columns,
                &exclude_columns,
                window,
            )
            .map_err(|error| crate::series_source::SeriesLoadError::Other(error.into()))
        }
        #[cfg(not(feature = "csv"))]
        {
            let _ = (self, window);
            Err(crate::series_source::SeriesLoadError::Other(
                "CSV support is disabled; enable the `csv` feature".into(),
            ))
        }
    }

    fn is_timestamped(&self) -> bool {
        self.time_column.is_some()
    }
}

/// A resolved series selection: either a configured TOML/inline spec or a
/// synthetic `time:` feature generated from the timestamp grid.
#[derive(Clone, Copy, Debug)]
pub enum ResolvedSpec<'a> {
    /// A TOML `[series]`/`[covariates]` entry or `name={...}` inline definition.
    Configured(&'a SeriesSpec),
    /// A `time:`-prefixed name; only valid as a covariate, never as a target.
    TimeFeature(crate::time_features::TimeFeature),
}

impl<'a> ResolvedSpec<'a> {
    /// The configured spec, if this selection is not a `time:` feature.
    pub fn configured(&self) -> Option<&'a SeriesSpec> {
        match self {
            Self::Configured(spec) => Some(spec),
            Self::TimeFeature(_) => None,
        }
    }
}

pub fn resolve_specs<'a>(
    selections: &'a [SeriesArg],
    config: Option<&'a ConfigFile>,
) -> Result<Vec<(&'a str, ResolvedSpec<'a>)>> {
    let mut names = HashSet::new();
    selections
        .iter()
        .map(|selection| {
            let name = selection.name.as_str();
            ensure!(names.insert(name), "Duplicate series {name:?}");
            if let Some(inline) = selection.inline.as_ref() {
                return Ok((name, ResolvedSpec::Configured(inline)));
            }
            if let Some(spec) = config.and_then(|config| {
                config
                    .series
                    .get(name)
                    .or_else(|| config.covariates.get(name))
            }) {
                return Ok((name, ResolvedSpec::Configured(spec)));
            }
            // Reserved prefix, resolved only when no TOML/inline entry exists.
            if let Some(feature) = name.strip_prefix("time:") {
                let feature = crate::time_features::TimeFeature::parse(feature)
                    .map_err(|error| anyhow::anyhow!(error))?;
                return Ok((name, ResolvedSpec::TimeFeature(feature)));
            }
            Err(anyhow::anyhow!(
                "Unknown series {name:?}; define it in --config or inline"
            ))
        })
        .collect()
}

impl SeriesSpec {
    pub fn effective_value_column<'a>(&'a self, options: &'a SourceOptions) -> Result<&'a str> {
        let column = self
            .value_column
            .as_deref()
            .or(options.value_column.as_deref())
            .context("A series requires value_column or --value-column")?;
        ensure!(!column.trim().is_empty(), "value_column cannot be empty");
        Ok(column)
    }

    pub fn effective_time_column<'a>(&'a self, options: &'a SourceOptions) -> Option<&'a str> {
        self.time_column
            .as_deref()
            .or(options.time_column.as_deref())
    }

    /// Whether this spec resolves to the given default CSV file and therefore
    /// shares its columns with a default-CSV target selection.
    pub fn shares_default_csv(&self, default_csv: Option<&Path>) -> bool {
        !self.external
            && default_csv.is_some_and(|path| {
                self.connection.is_none() && self.csv.as_deref().is_none_or(|csv| csv == path)
            })
    }

    pub fn positional_csv_time_column(&self, path: &Path) -> Option<&str> {
        if self.connection.is_none() && self.csv.as_deref().is_none_or(|csv| csv == path) {
            self.time_column.as_deref()
        } else {
            None
        }
    }

    /// Binds an external series from the pre-registered data sources by name.
    ///
    /// The bound source defines all lookup details; the spec therefore accepts
    /// only pipeline-side settings (aggregation, fill rules).
    pub(crate) fn bind_external(
        &self,
        name: &str,
        sources: &crate::series_source::SeriesSourceMap,
    ) -> Result<std::sync::Arc<dyn crate::series_source::SeriesSource>> {
        ensure!(
            self.csv.is_none()
                && self.headers.is_none()
                && self.connection.is_none()
                && self.table.is_none()
                && self.time_column.is_none()
                && self.value_column.is_none()
                && self.filters.is_empty()
                && self.query_interval.is_none(),
            "External series do not accept source options; the bound data source defines them"
        );
        sources
            .get(name)
            .cloned()
            .with_context(|| format!("External series {name:?} has no entry in the data sources"))
    }

    pub(crate) fn bind(
        &self,
        default_csv: Option<&CsvSource>,
        options: &SourceOptions,
        config: Option<&ConfigFile>,
    ) -> Result<std::sync::Arc<dyn crate::series_source::SeriesSource>> {
        let value_column = self.effective_value_column(options)?;
        ensure!(
            self.csv.is_none() || self.connection.is_none(),
            "csv and connection are mutually exclusive"
        );
        let target_csv = default_csv;
        if self.csv.is_some() || (self.connection.is_none() && target_csv.is_some()) {
            ensure!(
                self.table.is_none() && self.filters.is_empty(),
                "CSV sources do not accept table or filters"
            );
            ensure!(
                self.query_interval.is_none(),
                "CSV sources do not accept query_interval"
            );
            let inherited =
                target_csv.filter(|csv| self.csv.as_deref().is_none_or(|path| path == csv.path));
            let path = self
                .csv
                .as_deref()
                .or(inherited.as_ref().map(|csv| csv.path.as_path()))
                .context("Missing CSV file")?;
            ensure!(!path.as_os_str().is_empty(), "csv cannot be empty");
            let inherited_time_column = inherited.as_ref().and_then(|csv| csv.time_column.clone());
            let time_column = self
                .effective_time_column(options)
                .map(str::to_owned)
                .or(inherited_time_column);
            ensure!(
                time_column
                    .as_deref()
                    .is_none_or(|column| !column.trim().is_empty()),
                "time_column cannot be empty"
            );
            Ok(std::sync::Arc::new(CsvSource {
                path: path.to_path_buf(),
                headers: self
                    .headers
                    .unwrap_or_else(|| inherited.as_ref().is_some_and(|csv| csv.headers)),
                time_column,
                value_columns: vec![value_column.to_owned()],
                exclude_columns: Vec::new(),
            }))
        } else {
            ensure!(
                self.headers.is_none(),
                "Database sources do not accept headers"
            );
            let connection = self
                .connection
                .as_deref()
                .or(options.connection.as_deref())
                .context("A database connection is required")?;
            let table = self
                .table
                .as_deref()
                .context("A database series requires table")?;
            let time_column = self
                .effective_time_column(options)
                .context("A database series requires time_column or --time-column")?;
            ensure!(
                !time_column.trim().is_empty(),
                "time_column cannot be empty"
            );
            let value_columns = [value_column.to_owned()];
            let query_interval = self
                .query_interval
                .as_deref()
                .map(parse_query_interval)
                .transpose()?;
            Ok(std::sync::Arc::new(DatabaseSource::new(
                config.context("Database series require --config")?,
                connection,
                table,
                time_column,
                &value_columns,
                self.filters
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
                query_interval,
            )?))
        }
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration;

    use super::{
        CsvSource, FilterValue, SeriesSpec, SourceOptions, parse_query_interval, parse_series_arg,
    };

    fn source_options(time_column: Option<&str>, value_column: Option<&str>) -> SourceOptions {
        SourceOptions {
            config_path: None,
            connection: None,
            time_column: time_column.map(str::to_owned),
            value_column: value_column.map(str::to_owned),
            from: None,
            to: None,
            step: None,
            timezone: None,
            fill: None,
            max_fill_gap: None,
        }
    }

    #[test]
    fn parses_typed_filter_values_from_toml_and_inline_definitions() {
        let toml = r#"
            filters = { name = "kitchen", floor = 2, gain = 1.5, active = true }
        "#;
        let spec: SeriesSpec = toml::from_str(toml).unwrap();
        let filters = spec.filters;
        assert_eq!(filters["name"], FilterValue::Text("kitchen".into()));
        assert_eq!(filters["floor"], FilterValue::Integer(2));
        assert_eq!(filters["gain"], FilterValue::Float(1.5));
        assert_eq!(filters["active"], FilterValue::Boolean(true));

        // Inline CLI definition uses the same parser.
        let inline =
            parse_series_arg("x={table='m',filters={floor=2,active=true,name='kitchen',gain=1.5}}")
                .unwrap()
                .inline
                .unwrap();
        assert_eq!(inline.filters["floor"], FilterValue::Integer(2));
        assert_eq!(inline.filters["active"], FilterValue::Boolean(true));
    }

    #[test]
    fn rejects_non_finite_and_non_scalar_filter_values() {
        for bad in [
            "filters = { x = nan }",
            "filters = { x = inf }",
            "filters = { x = -inf }",
            "filters = { x = [1, 2] }",
            "filters = { x = 1979-05-27 }",
        ] {
            assert!(
                toml::from_str::<SeriesSpec>(bad).is_err(),
                "expected parse error for {bad}"
            );
        }
    }

    #[test]
    fn series_inherits_global_column_defaults() {
        let selection = parse_series_arg("temperature={table='weather'}").unwrap();
        let spec = selection.inline.unwrap();
        let options = source_options(Some("observed_at"), Some("reading"));

        assert_eq!(spec.effective_time_column(&options), Some("observed_at"));
        assert_eq!(spec.effective_value_column(&options).unwrap(), "reading");
    }

    #[test]
    fn explicit_series_columns_override_global_defaults() {
        let selection = parse_series_arg(
            "temperature={table='weather',time_column='recorded_at',value_column='celsius'}",
        )
        .unwrap();
        let spec = selection.inline.unwrap();
        let options = source_options(Some("observed_at"), Some("reading"));

        assert_eq!(spec.effective_time_column(&options), Some("recorded_at"));
        assert_eq!(spec.effective_value_column(&options).unwrap(), "celsius");
    }

    #[test]
    fn selected_series_without_value_column_requires_global_default() {
        let selection = parse_series_arg("temperature={table='weather'}").unwrap();
        let spec: SeriesSpec = selection.inline.unwrap();
        let options = source_options(None, None);

        assert_eq!(
            spec.effective_value_column(&options)
                .unwrap_err()
                .to_string(),
            "A series requires value_column or --value-column"
        );
    }

    #[test]
    fn rejects_query_interval_for_csv_and_invalid_durations() {
        let options = source_options(Some("time"), Some("value"));
        let spec: SeriesSpec = toml::from_str("query_interval = '90s'").unwrap();
        let default_csv = CsvSource {
            path: "values.csv".into(),
            headers: true,
            time_column: Some("time".into()),
            value_columns: Vec::new(),
            exclude_columns: Vec::new(),
        };

        let error = spec
            .bind(Some(&default_csv), &options, None)
            .expect_err("binding a CSV series with query_interval must fail")
            .to_string();
        assert_eq!(error, "CSV sources do not accept query_interval");

        for value in ["0s", "2", "3weeks", "18446744073709551615d"] {
            assert!(parse_query_interval(value).is_err());
        }
        assert_eq!(parse_query_interval("90s").unwrap(), Duration::seconds(90));
    }
}
