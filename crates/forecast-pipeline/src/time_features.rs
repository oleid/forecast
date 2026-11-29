//! Synthetic, grid-based time-feature sources (`time:` series names).
//!
//! A [`TimeFeatureSource`] implements [`SeriesSource`] without reading any
//! CSV or database: for every point of the timestamp grid it derives calendar
//! features (weekday, hour, month as cyclic sin/cos pairs; weekend as a 0/1
//! flag) from each timestamp converted to the configured timezone (UTC by
//! default) and serves them as timestamped [`RawSeries`]. Because the output is
//! timestamped, time features flow through rasterization and aggregation like
//! any other source and can serve as both past and known-future covariates.

use chrono::{DateTime, Datelike, Duration, TimeZone, Timelike, Utc};

use crate::series::{RawObservation, RawSeries, TimePoint};
use crate::series_source::{LoadWindow, SeriesLoadError, SeriesSource};

/// A cyclic calendar feature available under the reserved `time:` name prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimeFeature {
    /// `sin/cos(2π · (days_since_monday + day_fraction) / 7)` — fractional weekday
    /// angle (0 = Monday), so the value moves every grid step even at sub-daily
    /// `--step`; channels `time:weekday_sin`, `time:weekday_cos`.
    Weekday,
    /// `sin/cos(2π · seconds_of_day / 86400)`; channels `time:hour_sin`, `time:hour_cos`.
    Hour,
    /// `1.0` on Saturday/Sunday, else `0.0`; channel `time:weekend`.
    Weekend,
    /// `sin/cos(2π · (month − 1 + (day − 1) / days_in_month) / 12)` — fractional
    /// month angle using the actual month length; channels `time:month_sin`,
    /// `time:month_cos`.
    Month,
}

impl TimeFeature {
    /// Parses the feature name after the `time:` prefix.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "weekday" => Ok(Self::Weekday),
            "hour" => Ok(Self::Hour),
            "weekend" => Ok(Self::Weekend),
            "month" => Ok(Self::Month),
            other => Err(format!(
                "Unknown time feature {other:?}; valid features: weekday, hour, weekend, month"
            )),
        }
    }

    /// The channel names this feature contributes, in channel order.
    pub fn channels(&self) -> &'static [&'static str] {
        match self {
            Self::Weekday => &["time:weekday_sin", "time:weekday_cos"],
            Self::Hour => &["time:hour_sin", "time:hour_cos"],
            Self::Weekend => &["time:weekend"],
            Self::Month => &["time:month_sin", "time:month_cos"],
        }
    }

    /// Computes the channel values for one local timestamp.
    fn values<Tz: TimeZone>(&self, local: &DateTime<Tz>) -> Vec<f32> {
        const TWO_PI: f64 = std::f64::consts::TAU;
        let angle = |fraction: f64| -> (f32, f32) {
            (
                (TWO_PI * fraction).sin() as f32,
                (TWO_PI * fraction).cos() as f32,
            )
        };
        match self {
            Self::Weekday => {
                let day_fraction = local.num_seconds_from_midnight() as f64 / 86_400.0;
                let (sin, cos) =
                    angle((local.weekday().num_days_from_monday() as f64 + day_fraction) / 7.0);
                vec![sin, cos]
            }
            Self::Hour => {
                let seconds = local.num_seconds_from_midnight() as f64;
                let (sin, cos) = angle(seconds / 86_400.0);
                vec![sin, cos]
            }
            Self::Weekend => {
                let weekend =
                    matches!(local.weekday(), chrono::Weekday::Sat | chrono::Weekday::Sun);
                vec![if weekend { 1.0 } else { 0.0 }]
            }
            Self::Month => {
                let month_fraction = (local.month() - 1) as f64
                    + (local.day() - 1) as f64 / f64::from(local.num_days_in_month());
                let (sin, cos) = angle(month_fraction / 12.0);
                vec![sin, cos]
            }
        }
    }
}

/// Resolves the timezone for time features.
///
/// Default is UTC (deterministic, matching the UTC time grid); `local`
/// selects the system-local zone (respecting `TZ`); anything else must be
/// an IANA name such as `Europe/Berlin`.
pub fn resolve_timezone(name: Option<&str>) -> Result<chrono_tz::Tz, String> {
    match name {
        None => Ok(chrono_tz::UTC),
        Some("local") => iana_time_zone::get_timezone()
            .map_err(|error| format!("Cannot determine the system timezone: {error}"))?
            .parse::<chrono_tz::Tz>()
            .map_err(|_| "The system timezone is not a valid IANA name".to_owned()),
        Some(name) => name.parse::<chrono_tz::Tz>().map_err(|_| {
            format!(
                "Unknown timezone {name:?}; expected an IANA name such as Europe/Berlin, or 'local'"
            )
        }),
    }
}

/// A [`SeriesSource`] that generates a [`TimeFeature`] on the timestamp grid.
///
/// The source knows the grid origin (`--from`) and `step` (`--step`) so it can
/// emit exactly the grid points; a load window may start before the origin
/// (e.g. extended by `max_hold`), in which case only aligned grid points are
/// emitted.
#[derive(Clone, Debug)]
pub struct TimeFeatureSource {
    feature: TimeFeature,
    origin: Option<DateTime<Utc>>,
    step: Option<Duration>,
    timezone: chrono_tz::Tz,
}

impl TimeFeatureSource {
    /// Binds a time feature to the grid defined by `SourceOptions` and the
    /// resolved timezone. `origin`/`step` may be absent for row-indexed runs;
    /// such sources are skipped by the pipeline before loading.
    pub fn new(
        feature: TimeFeature,
        origin: Option<DateTime<Utc>>,
        step: Option<Duration>,
        timezone: chrono_tz::Tz,
    ) -> Self {
        Self {
            feature,
            origin,
            step,
            timezone,
        }
    }

    /// Grid timestamps in `[from, to)` aligned to `origin + k·step`.
    fn grid_points(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<DateTime<Utc>>, String> {
        let (origin, step) = self.origin.zip(self.step).ok_or_else(|| {
            "Time features require a timestamp grid (--from/--to/--step)".to_owned()
        })?;
        let step_ns = step.num_nanoseconds().ok_or("--step is too large")?;
        if step_ns <= 0 {
            return Err("--step must be positive".into());
        }
        let offset_ns = from
            .signed_duration_since(origin)
            .num_nanoseconds()
            .ok_or("The load window is outside the supported range")?;
        // First grid point >= from (ceil division; truncation toward zero is
        // already a ceil for negative offsets).
        let offset = i128::from(offset_ns);
        let step = i128::from(step_ns);
        let k = if offset >= 0 {
            (offset + step - 1) / step
        } else {
            offset / step
        };
        let mut current = k.checked_mul(step).ok_or("The grid is too large")?;
        let mut points = Vec::new();
        while origin
            .checked_add_signed(Duration::nanoseconds(
                i64::try_from(current).map_err(|_| "The grid is too large")?,
            ))
            .is_some_and(|time| time < to)
        {
            points.push(
                origin
                    + Duration::nanoseconds(
                        i64::try_from(current).map_err(|_| "The grid is too large")?,
                    ),
            );
            current = current.checked_add(step).ok_or("The grid is too large")?;
        }
        Ok(points)
    }
}

impl SeriesSource for TimeFeatureSource {
    fn load(&self, window: LoadWindow) -> Result<Vec<RawSeries>, SeriesLoadError> {
        let LoadWindow::Window((from, to)) = window else {
            return Err(SeriesLoadError::Other(
                "Time features are timestamped and do not support loading the entire series".into(),
            ));
        };
        let points = self
            .grid_points(from, to)
            .map_err(|error| SeriesLoadError::Other(error.into()))?;
        let channels = self.feature.channels();
        let mut series: Vec<RawSeries> = channels
            .iter()
            .map(|name| RawSeries {
                name: (*name).to_owned(),
                observations: Vec::with_capacity(points.len()),
            })
            .collect();
        for point in points {
            let local = point.with_timezone(&self.timezone);
            let values = self.feature.values(&local);
            debug_assert_eq!(values.len(), series.len());
            for (channel, value) in series.iter_mut().zip(values) {
                channel.observations.push(RawObservation {
                    time: TimePoint::Timestamp(point),
                    value: Some(value),
                });
            }
        }
        Ok(series)
    }

    fn is_timestamped(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(feature: TimeFeature, timezone: chrono_tz::Tz) -> TimeFeatureSource {
        source_with_step(feature, timezone, Duration::hours(1))
    }

    fn source_with_step(
        feature: TimeFeature,
        timezone: chrono_tz::Tz,
        step: Duration,
    ) -> TimeFeatureSource {
        TimeFeatureSource::new(
            feature,
            Some("2026-01-02T00:00:00Z".parse().unwrap()),
            Some(step),
            timezone,
        )
    }

    fn load_window(source: &TimeFeatureSource, from: &str, to: &str) -> Vec<RawSeries> {
        source
            .load(LoadWindow::Window((
                from.parse().unwrap(),
                to.parse().unwrap(),
            )))
            .unwrap()
    }

    #[test]
    fn weekday_of_friday_2026_01_02_is_fractional_sin_cos_pair() {
        // 2026-01-02 is a Friday = day 4 from Monday; the angle includes the
        // day fraction, so it advances with each hourly grid point.
        let series = load_window(
            &source(TimeFeature::Weekday, chrono_tz::UTC),
            "2026-01-02T00:00:00Z",
            "2026-01-02T03:00:00Z",
        );
        assert_eq!(series.len(), 2);
        assert_eq!(series[0].name, "time:weekday_sin");
        assert_eq!(series[1].name, "time:weekday_cos");
        for (i, observation) in series[0].observations.iter().enumerate() {
            let fraction = (4.0 + i as f64 / 24.0) / 7.0;
            let angle = std::f64::consts::TAU * fraction;
            assert!((observation.value.unwrap() - angle.sin() as f32).abs() < 1e-6);
            assert!((series[1].observations[i].value.unwrap() - angle.cos() as f32).abs() < 1e-6);
        }
        assert_eq!(
            series[0].observations[0].time,
            TimePoint::Timestamp("2026-01-02T00:00:00Z".parse().unwrap())
        );
    }

    #[test]
    fn weekend_flag_and_month_channels() {
        // 2026-01-03 is a Saturday, 2026-01-04 a Sunday, 2026-01-05 a Monday;
        // a 24h grid emits one point per day at 00:00 UTC.
        let weekend = load_window(
            &source_with_step(TimeFeature::Weekend, chrono_tz::UTC, Duration::hours(24)),
            "2026-01-03T00:00:00Z",
            "2026-01-06T00:00:00Z",
        );
        let flags: Vec<f32> = weekend[0]
            .observations
            .iter()
            .map(|observation| observation.value.unwrap())
            .collect();
        assert_eq!(flags, [1.0, 1.0, 0.0]);

        let month = load_window(
            &source_with_step(TimeFeature::Month, chrono_tz::UTC, Duration::hours(24)),
            "2026-01-15T00:00:00Z",
            "2026-01-16T00:00:00Z",
        );
        // January, day 15 of 31: fraction = (0 + 14/31) / 12.
        let angle = std::f64::consts::TAU * (14.0 / 31.0) / 12.0;
        let sin = month[0].observations[0].value.unwrap();
        let cos = month[1].observations[0].value.unwrap();
        assert!((sin - angle.sin() as f32).abs() < 1e-6);
        assert!((cos - angle.cos() as f32).abs() < 1e-6);
    }

    #[test]
    fn timezone_shifts_the_local_day() {
        // Sunday 2026-01-04 23:00 UTC is Monday 2026-01-05 00:00 in Europe/Berlin;
        // use a 30m grid so 23:30 UTC is not a grid point, 23:00/00:00 are.
        let utc = load_window(
            &source_with_step(TimeFeature::Weekend, chrono_tz::UTC, Duration::minutes(30)),
            "2026-01-04T23:00:00Z",
            "2026-01-05T01:00:00Z",
        );
        let berlin = load_window(
            &source_with_step(
                TimeFeature::Weekend,
                chrono_tz::Europe::Berlin,
                Duration::minutes(30),
            ),
            "2026-01-04T23:00:00Z",
            "2026-01-05T01:00:00Z",
        );
        let flag = |series: &Vec<RawSeries>| series[0].observations[0].value.unwrap();
        assert_eq!(flag(&utc), 1.0); // Sunday in UTC
        assert_eq!(flag(&berlin), 0.0); // Monday in Berlin

        let hour_berlin = load_window(
            &source_with_step(
                TimeFeature::Hour,
                chrono_tz::Europe::Berlin,
                Duration::minutes(30),
            ),
            "2026-01-05T00:00:00Z",
            "2026-01-05T00:30:00Z",
        );
        // 2026-01-05T00:00:00Z is 01:00 local in Berlin -> 3600 seconds of day.
        let angle = std::f64::consts::TAU * 3600.0 / 86_400.0;
        let sin = hour_berlin[0].observations[0].value.unwrap();
        assert!((sin - angle.sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn load_window_before_origin_emits_only_aligned_grid_points() {
        // max_hold can extend the window before --from; only grid points count.
        let series = load_window(
            &source(TimeFeature::Weekend, chrono_tz::UTC),
            "2026-01-01T23:30:00Z",
            "2026-01-02T02:00:00Z",
        );
        let times: Vec<_> = series[0]
            .observations
            .iter()
            .map(|observation| observation.time.clone())
            .collect();
        assert_eq!(
            times,
            vec![
                TimePoint::Timestamp("2026-01-02T00:00:00Z".parse().unwrap()),
                TimePoint::Timestamp("2026-01-02T01:00:00Z".parse().unwrap()),
            ]
        );
    }

    #[test]
    fn empty_window_yields_no_points() {
        // The grid extends infinitely in both directions, so any nonempty
        // window contains points; only from >= to is empty.
        let series = load_window(
            &source(TimeFeature::Weekend, chrono_tz::UTC),
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",
        );
        assert!(series.iter().all(|channel| channel.observations.is_empty()));
    }

    #[test]
    fn entire_load_is_rejected_and_missing_grid_is_an_error() {
        let source = source(TimeFeature::Hour, chrono_tz::UTC);
        assert!(source.load(LoadWindow::Entire).is_err());
        let no_grid = TimeFeatureSource::new(TimeFeature::Hour, None, None, chrono_tz::UTC);
        let error = no_grid
            .load(LoadWindow::Window((
                "2026-01-02T00:00:00Z".parse().unwrap(),
                "2026-01-02T01:00:00Z".parse().unwrap(),
            )))
            .unwrap_err()
            .to_string();
        assert!(error.contains("timestamp grid"));
    }

    #[test]
    fn feature_names_parse_and_reject_unknown() {
        assert_eq!(TimeFeature::parse("weekday"), Ok(TimeFeature::Weekday));
        assert_eq!(TimeFeature::parse("hour"), Ok(TimeFeature::Hour));
        assert_eq!(TimeFeature::parse("weekend"), Ok(TimeFeature::Weekend));
        assert_eq!(TimeFeature::parse("month"), Ok(TimeFeature::Month));
        let error = TimeFeature::parse("foo").unwrap_err();
        assert!(error.contains("weekday, hour, weekend, month"));
        assert_eq!(
            resolve_timezone(Some("Europe/Berlin")).unwrap(),
            chrono_tz::Europe::Berlin
        );
        assert!(resolve_timezone(Some("Mars/Olympus")).is_err());
        // Default is UTC for deterministic, grid-consistent results.
        assert_eq!(resolve_timezone(None).unwrap(), chrono_tz::UTC);
        assert!(resolve_timezone(Some("local")).is_ok());
    }
}
