//! The bound data-source abstraction.
//!
//! A [`SeriesSource`] is bound to exactly one series *selection*: all lookup
//! details (table, columns, filters, connections) are resolved when the
//! source is bound, not on every load. Implementations serve raw,
//! irregularly spaced observations; rasterization, aggregation, and gap
//! filling stay in the pipeline.

use crate::series::{RawSeries, TimeWindow};

/// Error while loading a bound series.
#[derive(Debug, thiserror::Error)]
pub enum SeriesLoadError {
    /// Database sources report their typed query errors.
    ///
    /// This variant is sealed: [`crate::database::DatabaseError`] is not
    /// exported, so external implementations can only wrap their own errors
    /// in [`SeriesLoadError::Other`].
    #[error(transparent)]
    Database(#[from] crate::database::DatabaseError),
    /// Any other source-specific failure (CSV, I/O, external sources).
    #[error(transparent)]
    Other(#[from] Box<dyn std::error::Error + Send + Sync>),
}

/// What a load is restricted to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoadWindow {
    /// Load only the window `[from, to)`.
    Window(TimeWindow),
    /// Load the entire series; only valid for row-indexed sources (a CSV
    /// without time column). Timestamped sources reject it.
    Entire,
}

/// A configured data source for one series selection.
///
/// Implementors are configuration-like values and must be safely
/// `Debug`-printable (redact secrets such as tokens).
pub trait SeriesSource: Send + Sync + std::fmt::Debug {
    /// Loads the bound series restricted to `window`.
    fn load(&self, window: LoadWindow) -> Result<Vec<RawSeries>, SeriesLoadError>;

    /// Whether the source yields absolute timestamps (`true`) or row indices.
    ///
    /// Decides before loading whether a time grid applies: timestamped series
    /// require `--from`/`--to`/`--step` and are loaded per grid window,
    /// row-indexed series are loaded whole. The pipeline asks the source
    /// instead of inspecting loaded data because database sources have no
    /// bounded default load.
    fn is_timestamped(&self) -> bool;
}

/// External data sources by series name, bound before preparation starts.
pub type SeriesSourceMap = std::collections::BTreeMap<String, std::sync::Arc<dyn SeriesSource>>;
