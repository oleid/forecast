//! Database/CSV loading, time-series preparation, and model inference.
//!
//! All entry points run synchronously on the calling thread. Async callers
//! should offload them to a blocking worker if the executor must stay responsive.

#[cfg(feature = "csv")]
mod csv_input;
// Without a database feature the module stays compilable for binding and
// configuration parsing, but query execution is feature-gated and its
// internals are intentionally unused.
#[cfg_attr(
    not(any(feature = "influx3", feature = "postgres")),
    allow(dead_code, unused_variables)
)]
mod database;
mod series;
mod series_config;
mod series_source;

use std::{collections::HashSet, num::NonZeroUsize, path::PathBuf, time::Duration as StdDuration};

use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use burn_timestral::{ForecastOptions, TimestralForecaster};
use chrono::{DateTime, Utc};
use clap::ValueEnum;
use series::{RasterOptions, RasterizedData};
use series_config::{SeriesSpec, resolve_specs};

pub use series_source::{LoadWindow, SeriesLoadError, SeriesSource, SeriesSourceMap};

pub use burn_timestral::{Forecast, TimestralVariant};
pub use series::{
    Aggregation, FillMethod, GridSpec, RawObservation, RawSeries, SeriesData, TimePoint,
    TimeWindow, parse_duration,
};
pub use series_config::{SeriesArg, SourceOptions, parse_series_arg};

/// Length of the forecast horizon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HorizonSpec {
    /// A positive number of grid steps.
    Steps(NonZeroUsize),
    /// A duration that must be a positive multiple of the timestamp grid interval.
    Duration(StdDuration),
}

impl HorizonSpec {
    fn resolve(self, grid: Option<&GridSpec>) -> Result<usize> {
        match self {
            Self::Steps(steps) => Ok(steps.get()),
            Self::Duration(duration) => grid
                .context("A duration HORIZON requires timestamped series; use a step count for row-indexed CSV")?
                .steps_for_duration(duration),
        }
    }
}

/// Compute device for model inference.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum ForecastBackend {
    /// CPU inference using the Flex backend.
    Cpu,
    #[cfg(feature = "wgpu")]
    /// GPU inference using WGPU.
    Wgpu,
}

/// Input and inference settings for one end-to-end forecast run.
#[derive(Clone, Debug)]
pub struct ForecastConfig {
    /// Default CSV input, if any.
    pub input: Option<PathBuf>,
    /// Length of the forecast horizon.
    pub horizon: HorizonSpec,
    /// Whether the default CSV starts with a header row.
    pub headers: bool,
    /// Optional directory containing model weights.
    pub model_dir: Option<PathBuf>,
    /// Model variant; `None` selects the model library's default.
    pub variant: Option<TimestralVariant>,
    /// Inference backend; `None` selects the default device.
    pub backend: Option<ForecastBackend>,
    /// Default aggregation for timestamped inputs.
    pub aggregation: Aggregation,
    /// Target selections, in output order; empty selects default CSV columns.
    pub values: Vec<SeriesArg>,
    /// Historical covariate selections, in model input order.
    pub covariates: Vec<SeriesArg>,
    /// Known-future covariate selections; each name must also appear in
    /// `covariates`, and its history is joined with the future values.
    pub known_covariates: Vec<SeriesArg>,
    /// Externally bound data sources by series name, referenced by series
    /// with `external = true`.
    pub data_sources: SeriesSourceMap,
    /// Shared source, time window, and gap-filling settings.
    pub source: SourceOptions,
}

/// Model inputs and diagnostics returned by data preparation.
#[derive(Debug)]
pub struct PreparedInputs {
    /// Target history in variate-major order.
    pub targets: SeriesData,
    /// Optional covariate history aligned to the target context grid.
    pub past_covariates: Option<SeriesData>,
    /// Known-future covariates joined from history and horizon values,
    /// shaped `(C, T + H)` with `context_length = T + H`.
    pub known_covariates: Option<SeriesData>,
    /// Names in target variate order.
    pub target_names: Vec<String>,
    /// Whether each target history value was imputed.
    pub target_filled: Vec<bool>,
    /// Observed targets in the backtest horizon. Empty for live forecasts.
    pub target_actual: Vec<Option<f32>>,
    /// Grid for target and covariate history.
    pub context_grid: GridSpec,
    /// Forecast horizon grid (also the actuals grid for backtests).
    pub actual_grid: GridSpec,
    /// Number of forecast steps per target.
    pub horizon_steps: usize,
    /// Nonfatal preparation diagnostics.
    pub warnings: Vec<String>,
    /// Requested and effective end times when a backtest window was shortened.
    pub adjusted_window: Option<(DateTime<Utc>, DateTime<Utc>)>,
}

/// Model forecast together with its prepared inputs and diagnostics.
#[derive(Debug)]
pub struct ForecastOutput {
    /// Inputs used for inference.
    pub inputs: PreparedInputs,
    /// Model predictions for the forecast horizon.
    pub forecast: Forecast,
}

/// Runs a backtest, holding out the last horizon steps as observed actuals.
pub fn forecast(config: ForecastConfig) -> Result<ForecastOutput> {
    let inputs = prepare_inputs(&config)?;
    forecast_prepared(config, inputs)
}

/// Forecasts from timestamped history without loading observations in the forecast horizon.
/// `config.source.to` is the exclusive end of history and the first forecast timestamp.
/// `config.horizon` determines the length of the forecast grid independently of the history.
pub fn forecast_live(config: ForecastConfig) -> Result<ForecastOutput> {
    let inputs = prepare_for_mode(&config, ForecastMode::Live)?;
    forecast_prepared(config, inputs)
}

/// Loads and prepares backtest inputs without running model inference.
pub fn prepare_inputs(config: &ForecastConfig) -> Result<PreparedInputs> {
    prepare_for_mode(config, ForecastMode::Backtest)
}

/// Runs inference for previously prepared inputs without reloading source data.
/// Only the model directory, variant, and backend are read from `config`.
pub fn forecast_prepared(config: ForecastConfig, inputs: PreparedInputs) -> Result<ForecastOutput> {
    let has_missing_targets = inputs.targets.values.iter().any(|value| !value.is_finite());
    let mut forecast_options = ForecastOptions::default();
    let has_past_covariates = inputs.past_covariates.is_some();
    let has_known_covariates = inputs.known_covariates.is_some();
    if let Some(past) = &inputs.past_covariates {
        forecast_options =
            forecast_options.with_past_covariates(past.values.clone(), past.num_variates);
    }
    if let Some(known) = &inputs.known_covariates {
        forecast_options =
            forecast_options.with_known_covariates(known.values.clone(), known.num_variates);
    }
    if has_missing_targets {
        forecast_options = forecast_options.with_observation_mask(
            inputs
                .targets
                .values
                .iter()
                .map(|value| value.is_finite())
                .collect(),
        );
    }
    let forecast_options = (has_past_covariates || has_known_covariates || has_missing_targets)
        .then_some(forecast_options);

    let device = match config.backend {
        None => Device::default(),
        Some(ForecastBackend::Cpu) => Device::flex(),
        #[cfg(feature = "wgpu")]
        Some(ForecastBackend::Wgpu) => Device::wgpu_options()
            .init()
            .context("Failed to initialize the WGPU backend")?,
    };
    let forecaster = TimestralForecaster::load(
        config.variant.unwrap_or_default(),
        config.model_dir.as_deref(),
        &device,
    )?;
    let forecast = forecaster.forecast(
        &inputs.targets.values,
        1,
        inputs.targets.num_variates,
        inputs.targets.context_length,
        inputs.horizon_steps,
        forecast_options.as_ref(),
    )?;

    Ok(ForecastOutput { inputs, forecast })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForecastMode {
    Backtest,
    Live,
}

fn prepare_for_mode(config: &ForecastConfig, mode: ForecastMode) -> Result<PreparedInputs> {
    let database_config = config
        .source
        .config_path
        .as_deref()
        .map(database::load_config)
        .transpose()?;
    prepare_inputs_with_config(config, database_config.as_ref(), mode)
}

fn prepare_inputs_with_config(
    config: &ForecastConfig,
    database_config: Option<&database::ConfigFile>,
    mode: ForecastMode,
) -> Result<PreparedInputs> {
    let target_specs = resolve_specs(&config.values, database_config)?;
    let covariate_specs = resolve_specs(&config.covariates, database_config)?;
    let known_specs = resolve_specs(&config.known_covariates, database_config)?;
    let target_names: Vec<&str> = target_specs.iter().map(|(name, _)| *name).collect();
    for (name, _) in covariate_specs.iter().chain(&known_specs) {
        ensure!(
            !target_names.contains(name),
            "Series {name:?} cannot be both target and covariate"
        );
    }
    let external_names: HashSet<&str> = target_specs
        .iter()
        .chain(&covariate_specs)
        .chain(&known_specs)
        .filter(|(_, spec)| spec.external)
        .map(|(name, _)| *name)
        .collect();
    let default_csv = config
        .input
        .as_deref()
        .map(|path| series_config::CsvSource {
            path: path.to_path_buf(),
            headers: config.headers,
            time_column: target_specs
                .iter()
                .find_map(|(_, spec)| spec.positional_csv_time_column(path))
                .or(config.source.time_column.as_deref())
                .map(str::to_owned),
            value_columns: Vec::new(),
            exclude_columns: Vec::new(),
        });

    let mut target_sources = resolve_sources(
        target_specs,
        "target series",
        default_csv.as_ref(),
        &config.source,
        database_config,
        &config.data_sources,
    )?;
    let default_target_exclusions = if target_sources.is_empty() {
        // Columns owned by covariate selections sharing the default CSV file.
        covariate_specs
            .iter()
            .chain(&known_specs)
            .filter(|(_, spec)| spec.shares_default_csv(config.input.as_deref()))
            .map(|(_, spec)| {
                spec.effective_value_column(&config.source)
                    .map(str::to_owned)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let covariates = resolve_sources(
        covariate_specs,
        "covariate",
        default_csv.as_ref(),
        &config.source,
        database_config,
        &config.data_sources,
    )?;
    let known_sources = resolve_sources(
        known_specs,
        "known covariate",
        default_csv.as_ref(),
        &config.source,
        database_config,
        &config.data_sources,
    )?;
    if target_sources.is_empty() {
        let mut default = default_csv.context("Database input requires --value")?;
        default.exclude_columns = default_target_exclusions;
        target_sources.push((None, std::sync::Arc::new(default)));
    }

    let timestamped = target_sources[0].1.is_timestamped();
    let all_sources = || {
        target_sources
            .iter()
            .chain(&covariates)
            .chain(&known_sources)
            .map(|(_, source)| source)
    };
    ensure!(
        all_sources().all(|source| source.is_timestamped() == timestamped),
        "Cannot mix absolute timestamps and row indices across target and covariate series"
    );
    ensure!(
        timestamped || mode == ForecastMode::Backtest,
        "Live forecasts require timestamped series"
    );
    let mut adjusted_window = None;
    let grid = if timestamped {
        let missing = config.source.missing_window_options();
        ensure!(
            missing.is_empty(),
            "Timestamped series require {}",
            missing.join(", ")
        );
        let from = config.source.from.as_deref().expect("validated window");
        let to = config.source.to.as_deref().expect("validated window");
        let step = config.source.step.as_deref().expect("validated window");
        let (grid, effective_to) = GridSpec::from_window(from, to, step)?;
        let requested_to = DateTime::parse_from_rfc3339(to)?.with_timezone(&Utc);
        if effective_to != requested_to {
            ensure!(
                mode == ForecastMode::Backtest,
                "Live forecast start (--to) must align with --from and --step"
            );
            adjusted_window = Some((requested_to, effective_to));
        }
        Some(grid)
    } else {
        ensure!(
            config.source.missing_window_options().len() == 3,
            "--from, --to, and --step require timestamped series"
        );
        None
    };

    let horizon = config.horizon.resolve(grid.as_ref())?;
    let grids = grid
        .as_ref()
        .map(|grid| match mode {
            ForecastMode::Backtest => grid.split_tail(horizon),
            ForecastMode::Live => Ok((grid.clone(), grid.following(horizon)?)),
        })
        .transpose()?;
    let mut warnings = Vec::new();
    for name in config.data_sources.keys() {
        if !external_names.contains(name.as_str()) {
            warnings.push(format!(
                "Data source {name:?} is registered but not referenced by any external series"
            ));
        }
    }
    let mut target_raw = Vec::new();
    for (selection, source) in target_sources {
        let (raw, raster) = load_series(&source, selection, grid.as_ref(), config)?;
        target_raw.push((selection.map(|(_, spec)| spec), raw, raster));
    }
    let (context_grid, actual_grid) = match grids {
        Some(grids) => grids,
        None => {
            let rows = target_raw[0].1[0].observations.len();
            ensure!(
                target_raw
                    .iter()
                    .flat_map(|(_, raw, _)| raw)
                    .all(|series| series.observations.len() == rows),
                "Row-indexed target series must have the same number of rows"
            );
            GridSpec::index(rows)?.split_tail(horizon)?
        }
    };
    let mut targets = SeriesData {
        values: Vec::new(),
        num_variates: 0,
        context_length: context_grid.len(),
    };
    let mut target_names = Vec::new();
    let mut target_filled = Vec::new();
    let mut target_actual = Vec::new();
    for (spec, raw, raster) in target_raw {
        let prepared = prepare_context(
            &raw,
            spec,
            &context_grid,
            &raster,
            &config.source,
            &mut warnings,
        )?;
        targets.values.extend(prepared.data.values);
        target_filled.extend(prepared.filled);
        if mode == ForecastMode::Backtest {
            target_actual.extend(series::rasterize_optional(&raw, &actual_grid, &raster)?);
        }
        targets.num_variates += prepared.data.num_variates;
        target_names.extend(raw.into_iter().map(|raw| raw.name));
    }
    let mut past = SeriesData {
        values: Vec::new(),
        num_variates: 0,
        context_length: targets.context_length,
    };
    let mut past_by_name: Vec<(&str, Vec<f32>)> = Vec::new();
    for (selection, source) in covariates {
        let (raw, raster) = load_series(&source, selection, Some(&context_grid), config)?;
        let spec = selection.map(|(_, spec)| spec);
        let prepared = prepare_context(
            &raw,
            spec,
            &context_grid,
            &raster,
            &config.source,
            &mut warnings,
        )?;
        if let Some((name, _)) = selection {
            past_by_name.push((name, prepared.data.values.clone()));
        }
        past.values.extend(prepared.data.values);
        past.num_variates += prepared.data.num_variates;
    }

    let mut known = SeriesData {
        values: Vec::new(),
        num_variates: 0,
        context_length: targets.context_length + horizon,
    };
    for (selection, source) in known_sources {
        let (name, _) = selection.expect("known covariates are always named selections");
        let (raw, raster) = load_series(&source, selection, Some(&actual_grid), config)?;
        let spec = selection.map(|(_, spec)| spec);
        let prepared = prepare_context(
            &raw,
            spec,
            &actual_grid,
            &raster,
            &config.source,
            &mut warnings,
        )?;
        let past_values = past_by_name
            .iter()
            .find(|(past_name, _)| *past_name == name)
            .map(|(_, values)| values)
            .with_context(|| {
                format!("Known covariate {name:?} requires a matching covariate history")
            })?;
        ensure!(
            past_values.len() == targets.context_length,
            "Covariate history for {name:?} has {} values; expected {} context steps",
            past_values.len(),
            targets.context_length
        );
        ensure!(
            prepared.data.num_variates == 1,
            "Expected exactly one known-future series for {name:?}"
        );
        known.values.extend(past_values.iter().copied());
        known.values.extend(prepared.data.values);
        known.num_variates += 1;
    }

    Ok(PreparedInputs {
        targets,
        past_covariates: (past.num_variates > 0).then_some(past),
        known_covariates: (known.num_variates > 0).then_some(known),
        target_names,
        target_filled,
        target_actual,
        context_grid,
        actual_grid,
        horizon_steps: horizon,
        warnings,
        adjusted_window,
    })
}

/// A resolved series with its optional named spec and bound data source.
type ResolvedSeries<'a> = (
    Option<(&'a str, &'a SeriesSpec)>,
    std::sync::Arc<dyn SeriesSource>,
);

fn resolve_sources<'a>(
    specs: Vec<(&'a str, &'a SeriesSpec)>,
    role: &str,
    default_csv: Option<&series_config::CsvSource>,
    options: &SourceOptions,
    database_config: Option<&database::ConfigFile>,
    data_sources: &SeriesSourceMap,
) -> Result<Vec<ResolvedSeries<'a>>> {
    specs
        .into_iter()
        .map(|(name, spec)| {
            let source = if spec.external {
                spec.bind_external(name, data_sources)
            } else {
                spec.bind(default_csv, options, database_config)
            }
            .with_context(|| format!("Invalid {role} {name:?}"))?;
            Ok((Some((name, spec)), source))
        })
        .collect()
}

fn load_series(
    source: &std::sync::Arc<dyn SeriesSource>,
    selection: Option<(&str, &SeriesSpec)>,
    grid: Option<&GridSpec>,
    config: &ForecastConfig,
) -> Result<(Vec<RawSeries>, RasterOptions)> {
    let (label, spec) = selection.map_or(("CSV targets", None), |(name, spec)| (name, Some(spec)));
    let (raster, window) = RasterOptions::for_input(
        grid,
        spec.and_then(|spec| spec.aggregation)
            .unwrap_or(config.aggregation),
        spec.and_then(|spec| spec.max_hold.as_deref()),
    )
    .with_context(|| format!("Invalid raster options for {label:?}"))?;
    let window = window.map_or(LoadWindow::Entire, LoadWindow::Window);
    let mut raw = source
        .load(window)
        .with_context(|| format!("Failed to load {label:?}"))?;
    ensure!(!raw.is_empty(), "No series were selected for {label:?}");
    if spec.is_some() {
        ensure!(raw.len() == 1, "Expected exactly one series for {label:?}");
        raw[0].name = label.to_owned();
    }
    Ok((raw, raster))
}

fn prepare_context(
    raw: &[RawSeries],
    spec: Option<&SeriesSpec>,
    grid: &GridSpec,
    raster: &RasterOptions,
    options: &SourceOptions,
    warnings: &mut Vec<String>,
) -> Result<RasterizedData> {
    let fill = spec
        .and_then(|spec| spec.fill)
        .or(options.fill)
        .unwrap_or_default();
    let limit = spec
        .and_then(|spec| spec.max_fill_gap.as_deref())
        .or(options.max_fill_gap.as_deref())
        .map(|value| series::max_fill_gap_steps(value, grid))
        .transpose()?;
    let fills = raw.iter().map(|raw| (raw.name.clone(), fill)).collect();
    let limits = raw
        .iter()
        .filter_map(|raw| limit.map(|limit| (raw.name.clone(), limit)))
        .collect();
    let prepared = series::rasterize_with_gap_limits(raw, grid, &fills, &limits, raster)?;
    for gaps in &prepared.unfilled_gaps {
        let reasons = gaps
            .reasons
            .iter()
            .map(|reason| format!("{} ({} gaps)", reason.reason, reason.gap_count))
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "series {:?} has {} unfilled gaps ({} steps total); longest {} ({} steps); reasons: {}",
            gaps.series_name,
            gaps.gap_count,
            gaps.total_steps,
            gaps.longest_range,
            gaps.longest_steps,
            reasons
        ));
    }
    Ok(prepared)
}

#[cfg(all(test, feature = "csv"))]
mod tests {
    use super::*;

    fn prepare_live_inputs(config: &ForecastConfig) -> Result<PreparedInputs> {
        prepare_for_mode(config, ForecastMode::Live)
    }

    #[test]
    fn csv_input_adapter_preserves_column_major_context_order() {
        let raw =
            csv_input::load(std::io::Cursor::new("10,1\n20,2\n30,3\n"), false, None, &[]).unwrap();
        let grid = GridSpec::index(3).unwrap();
        let options = RasterOptions::for_grid(&grid, Aggregation::TimeWeightedMean, None).unwrap();
        let context = series::rasterize(&raw, &grid, &Default::default(), &options).unwrap();

        assert_eq!(context.num_variates, 2);
        assert_eq!(context.context_length, 3);
        assert_eq!(context.values, vec![10.0, 20.0, 30.0, 1.0, 2.0, 3.0]);
    }

    const START: &str = "2026-01-02T00:00:00Z";
    const CUTOFF: &str = "2026-01-02T00:10:00Z";

    fn config() -> ForecastConfig {
        ForecastConfig {
            input: Some(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/live_inputs.csv"),
            ),
            horizon: HorizonSpec::Duration(StdDuration::from_secs(15 * 60)),
            headers: true,
            model_dir: None,
            variant: None,
            backend: None,
            aggregation: Aggregation::Last,
            values: vec![],
            covariates: vec![parse_series_arg("temperature={value_column='temperature'}").unwrap()],
            known_covariates: Vec::new(),
            data_sources: SeriesSourceMap::new(),
            source: SourceOptions {
                config_path: None,
                connection: None,
                time_column: Some("time".into()),
                value_column: None,
                from: Some(START.into()),
                to: Some(CUTOFF.into()),
                step: Some("5m".into()),
                fill: None,
                max_fill_gap: None,
            },
        }
    }

    #[test]
    fn live_uses_only_history_and_forecasts_from_the_exclusive_cutoff() {
        let inputs = prepare_live_inputs(&config()).unwrap();
        assert_eq!(inputs.targets.context_length, 2);
        assert_eq!(inputs.target_names, ["load"]);
        assert_eq!(inputs.targets.values, [10.0, 20.0]);
        assert_eq!(inputs.past_covariates.unwrap().values, [1.0, 2.0]);
        assert!(inputs.target_actual.is_empty());
        assert!(inputs.adjusted_window.is_none());
        assert_eq!(inputs.horizon_steps, 3);
        assert_eq!(inputs.actual_grid.len(), 3);
        let (_, context_end) = inputs.context_grid.time_bounds().unwrap();
        let (forecast_start, forecast_end) = inputs.actual_grid.time_bounds().unwrap();
        assert_eq!(forecast_start, context_end);
        assert_eq!(forecast_start, CUTOFF.parse::<DateTime<Utc>>().unwrap());
        assert_eq!(
            forecast_end,
            "2026-01-02T00:25:00Z".parse::<DateTime<Utc>>().unwrap()
        );
    }

    #[test]
    fn backtest_still_reserves_the_tail_for_actuals() {
        let mut config = config();
        config.source.to = Some("2026-01-02T00:20:00Z".into());
        config.horizon = HorizonSpec::Steps(NonZeroUsize::new(2).unwrap());
        let inputs = prepare_inputs(&config).unwrap();
        assert_eq!(inputs.targets.values, [10.0, 20.0]);
        assert_eq!(inputs.past_covariates.unwrap().values, [1.0, 2.0]);
        assert_eq!(inputs.target_actual, [Some(30.0), Some(40.0)]);
    }

    #[test]
    fn live_rejects_invalid_windows_and_horizons() {
        let mut config = config();
        config.source.to = Some("2026-01-02T00:11:00Z".into());
        assert!(
            prepare_live_inputs(&config)
                .unwrap_err()
                .to_string()
                .contains("must align")
        );
        config.source.to = Some(START.into());
        assert!(prepare_live_inputs(&config).is_err());
        config.source.to = Some(CUTOFF.into());
        config.horizon = HorizonSpec::Steps(NonZeroUsize::MAX);
        assert!(
            prepare_live_inputs(&config)
                .unwrap_err()
                .to_string()
                .contains("Grid is too large")
        );
        config.source.time_column = None;
        assert!(
            prepare_live_inputs(&config)
                .unwrap_err()
                .to_string()
                .contains("require timestamped")
        );
    }

    /// A named, in-memory data source for external series binding.
    #[derive(Debug)]
    struct StubSource {
        timestamped: bool,
        observations: Vec<series::RawObservation>,
        windows: std::sync::Mutex<Vec<Option<series::TimeWindow>>>,
    }

    impl StubSource {
        fn timestamped(observations: Vec<series::RawObservation>) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                timestamped: true,
                observations,
                windows: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn row_indexed() -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                timestamped: false,
                observations: Vec::new(),
                windows: std::sync::Mutex::new(Vec::new()),
            })
        }

        fn at(timestamp: &str, value: f32) -> series::RawObservation {
            series::RawObservation {
                time: series::TimePoint::Timestamp(timestamp.parse().unwrap()),
                value: Some(value),
            }
        }
    }

    impl series_source::SeriesSource for StubSource {
        fn load(
            &self,
            window: series_source::LoadWindow,
        ) -> Result<Vec<series::RawSeries>, series_source::SeriesLoadError> {
            let window = match window {
                series_source::LoadWindow::Window(window) => Some(window),
                series_source::LoadWindow::Entire => None,
            };
            self.windows.lock().unwrap().push(window);
            let observations = match window {
                Some((from, to)) => self
                    .observations
                    .iter()
                    .filter(|observation| match observation.time {
                        series::TimePoint::Timestamp(time) => time >= from && time < to,
                        series::TimePoint::Index(_) => false,
                    })
                    .cloned()
                    .collect(),
                None => self.observations.clone(),
            };
            Ok(vec![series::RawSeries {
                name: "stub".into(),
                observations,
            }])
        }

        fn is_timestamped(&self) -> bool {
            self.timestamped
        }
    }

    /// Target from the CSV fixture, one external series as covariate and
    /// known-future covariate, bound to a stub data source.
    fn external_config() -> (ForecastConfig, std::sync::Arc<StubSource>) {
        let mut config = config();
        config.covariates =
            vec![parse_series_arg("temperature_ext={value_column='temperature'}").unwrap()];
        config.known_covariates =
            vec![parse_series_arg("temperature_ext={external=true}").unwrap()];
        let stub = StubSource::timestamped(vec![
            StubSource::at("2026-01-02T00:10:00Z", 11.0),
            StubSource::at("2026-01-02T00:15:00Z", 12.0),
            StubSource::at("2026-01-02T00:20:00Z", 13.0),
        ]);
        config
            .data_sources
            .insert("temperature_ext".into(), stub.clone());
        (config, stub)
    }

    #[test]
    fn external_known_covariate_joins_history_and_forecast() {
        let (config, stub) = external_config();
        let inputs = prepare_live_inputs(&config).unwrap();
        let known = inputs.known_covariates.unwrap();
        assert_eq!(known.context_length, 5);
        assert_eq!(known.num_variates, 1);
        assert_eq!(known.values, [1.0, 2.0, 11.0, 12.0, 13.0]);
        assert!(inputs.warnings.is_empty());
        // The external known covariate is loaded over the forecast window.
        assert_eq!(
            stub.windows.lock().unwrap().clone(),
            [Some((
                CUTOFF.parse::<DateTime<Utc>>().unwrap(),
                "2026-01-02T00:25:00Z".parse::<DateTime<Utc>>().unwrap()
            ))]
        );
    }

    #[test]
    fn external_known_covariate_requires_a_history_of_the_same_series() {
        let mut config = external_config().0;
        config.covariates = vec![parse_series_arg("other={value_column='temperature'}").unwrap()];
        let error = prepare_live_inputs(&config).unwrap_err();
        assert!(format!("{error:#}").contains("requires a matching covariate history"));
    }

    #[test]
    fn external_series_require_a_registry_entry() {
        let mut config = external_config().0;
        config.data_sources.clear();
        let error = prepare_live_inputs(&config).unwrap_err();
        assert!(format!("{error:#}").contains("has no entry in the data sources"));
    }

    #[test]
    fn external_series_reject_source_options() {
        let mut config = external_config().0;
        config.known_covariates = vec![
            parse_series_arg("temperature_ext={external=true, value_column='temperature'}")
                .unwrap(),
        ];
        let error = prepare_live_inputs(&config).unwrap_err();
        assert!(format!("{error:#}").contains("External series do not accept source options"));
    }

    #[test]
    fn target_names_cannot_reappear_as_covariates() {
        let mut config = config();
        config.values = vec![parse_series_arg("load={value_column='load'}").unwrap()];
        config.covariates = vec![parse_series_arg("load={value_column='load'}").unwrap()];
        let error = prepare_live_inputs(&config).unwrap_err();
        assert!(format!("{error:#}").contains("cannot be both target and covariate"));
    }

    #[test]
    fn default_csv_target_excludes_known_covariate_columns() {
        let mut config = config();
        config.input = Some(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shared_columns.csv"),
        );
        config.values = Vec::new();
        config.covariates = vec![
            parse_series_arg("temperature={value_column='temperature'}").unwrap(),
            // The past history of `weather` reads a different column, so only
            // the known-covariate entry owns the `weather` column.
            parse_series_arg("weather={value_column='temperature'}").unwrap(),
        ];
        config.known_covariates =
            vec![parse_series_arg("weather={value_column='weather'}").unwrap()];
        let inputs = prepare_live_inputs(&config).unwrap();
        // Only `load` remains as target; `temperature` (past covariate) and
        // `weather` (known covariate) are excluded from the default selection.
        assert_eq!(inputs.target_names, ["load"]);
        assert_eq!(inputs.targets.values, [10.0, 20.0]);
        let known = inputs.known_covariates.unwrap();
        // History [1, 2] joined with the forecast window [300, 400, 500].
        assert_eq!(known.values, [1.0, 2.0, 300.0, 400.0, 500.0]);
        assert_eq!(known.context_length, 5);
    }

    #[test]
    fn unreferenced_data_sources_are_reported_as_warnings() {
        let mut config = external_config().0;
        config
            .data_sources
            .insert("unused".into(), StubSource::timestamped(vec![]));
        let inputs = prepare_live_inputs(&config).unwrap();
        assert!(inputs.warnings.iter().any(|warning| {
            warning.contains("Data source \"unused\" is registered but not referenced")
        }));
    }

    #[test]
    fn external_series_must_match_the_target_timestamping() {
        let mut config = external_config().0;
        config
            .data_sources
            .insert("row_indexed".into(), StubSource::row_indexed());
        config.covariates = vec![parse_series_arg("row_indexed={external=true}").unwrap()];
        config.known_covariates = vec![parse_series_arg("row_indexed={external=true}").unwrap()];
        let error = prepare_live_inputs(&config).unwrap_err();
        assert!(format!("{error:#}").contains("Cannot mix absolute timestamps and row indices"));
    }
}
