#[cfg(feature = "influx3")]
use std::io::Read;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Duration, NaiveDateTime, TimeZone, Utc};
#[cfg(feature = "postgres")]
use postgres::{
    error::SqlState,
    types::{ToSql, Type},
};
use serde::Deserialize;
use thiserror::Error;

use crate::series::{RawObservation, RawSeries, TimePoint, TimeWindow};
use crate::series_config::{FilterValue, SeriesSpec};

#[derive(Debug, Error)]
pub enum DatabaseError {
    #[error("Failed to read database configuration {path}: {source}")]
    ReadConfig {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    // Deliberately no `#[source]`: toml's error display echoes the offending
    // line, which could contain a cleartext credential from a rejected field.
    #[error("Invalid TOML database configuration {0}")]
    ParseConfig(PathBuf),
    #[error("No database connection named {0:?} exists in the configuration")]
    UnknownConnection(String),
    #[error("Connection {0:?} has an unsupported provider; expected influxdb3 or timescaledb")]
    UnsupportedProvider(String),
    #[error("Database URL or database name is missing from the selected connection")]
    IncompleteConnection,
    #[error(
        "Connection {connection:?} is missing the required `{field}` field naming the \
         environment variable that holds the credential"
    )]
    MissingCredentialField {
        connection: String,
        field: &'static str,
    },
    #[error(
        "Environment variable {variable:?} required by connection {connection:?} is not set or empty"
    )]
    MissingCredential {
        connection: String,
        variable: String,
    },
    #[error(
        "Connection {connection:?} must not embed a password in its URL; \
         set `{field}` instead"
    )]
    PasswordInUrl {
        connection: String,
        field: &'static str,
    },
    #[error("Connection {connection:?} must use a URL with scheme {expected}")]
    InvalidConnectionUrl {
        connection: String,
        expected: String,
    },
    #[error("Connection {connection:?} is a {provider} connection and must not set `{field}`")]
    WrongProviderCredentialField {
        connection: String,
        provider: &'static str,
        field: &'static str,
    },
    #[error("Invalid SQL identifier: {0:?}")]
    InvalidIdentifier(String),
    #[error("Database connection failed")]
    Connection,
    #[error("Database request failed")]
    Request,
    #[error("Database request failed: {0}")]
    RequestDetail(String),
    #[cfg(feature = "postgres")]
    #[error("Filter for column {column:?} is incompatible with PostgreSQL type {expected}")]
    FilterType { column: String, expected: Type },
    #[cfg(feature = "postgres")]
    #[error("Filter for column {column:?} is out of range for PostgreSQL type {expected}")]
    FilterOutOfRange { column: String, expected: Type },
    #[error("Database returned HTTP status {0}")]
    HttpStatus(u16),
    #[error("Database query exceeded a file limit")]
    QueryFileLimit,
    #[error("Database query exceeded a file limit and [{from}, {to}) cannot be split further")]
    QueryFileLimitAtMinimum {
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    },
    #[error("Database returned invalid or unexpected query data")]
    InvalidResponse,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Provider {
    Unsupported,
    #[cfg(feature = "influx3")]
    InfluxDb3,
    #[cfg(feature = "postgres")]
    TimescaleDb,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigFile {
    #[serde(default)]
    connections: Vec<ConnectionConfig>,
    #[serde(default)]
    pub series: std::collections::BTreeMap<String, SeriesSpec>,
    #[serde(default)]
    pub covariates: std::collections::BTreeMap<String, SeriesSpec>,
}

impl std::fmt::Debug for ConfigFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConfigFile")
            .field("connections", &self.connections)
            .field("series", &self.series)
            .field("covariates", &self.covariates)
            .finish()
    }
}

/// A named database connection. Credentials are never stored here; each
/// provider names the environment variable to read them from
/// (`token_env` / `password_env`), and the URL must not embed a password.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConnectionConfig {
    name: String,
    provider: String,
    url: String,
    #[cfg(feature = "influx3")]
    database: Option<String>,
    #[cfg(feature = "influx3")]
    token_env: Option<String>,
    #[cfg(feature = "postgres")]
    password_env: Option<String>,
}

impl std::fmt::Debug for ConnectionConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("ConnectionConfig");
        debug
            .field("name", &self.name)
            .field("provider", &self.provider)
            .field("url", &redact_url_password(&self.url));
        #[cfg(feature = "influx3")]
        debug
            .field("database", &self.database)
            .field("token_env", &self.token_env);
        #[cfg(feature = "postgres")]
        debug.field("password_env", &self.password_env);
        debug.finish()
    }
}

struct Connection {
    provider: Provider,
    url: String,
    #[cfg(feature = "influx3")]
    database: String,
    #[cfg(feature = "influx3")]
    token: String,
    #[cfg(feature = "postgres")]
    password: Option<String>,
}

// Manual impl redacts the resolved credential so a stray `{:?}` can never
// leak it. The URL is likewise scrubbed of any password component.
impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("Connection");
        debug
            .field("provider", &self.provider)
            .field("url", &redact_url_password(&self.url));
        #[cfg(feature = "influx3")]
        debug
            .field("database", &self.database)
            .field("token", &"<redacted>");
        #[cfg(feature = "postgres")]
        debug.field("password", &self.password.as_ref().map(|_| "<redacted>"));
        debug.finish()
    }
}

/// Splits a `scheme://...` connection URL into its scheme and the remainder.
/// Returns `None` for strings without a scheme (e.g. libpq key-value form).
/// Splits a `scheme://...` connection URL into its scheme and the remainder.
/// Returns `None` for strings without a scheme (e.g. libpq key-value form).
fn split_scheme(url: &str) -> Option<(&str, &str)> {
    url.split_once("://")
}

/// Splits the part after `scheme://` into userinfo, host-and-path, and query
/// the same way `postgres::Config` does: the userinfo ends at the FIRST
/// `@`, and the query starts at the first `?` after that (a `?` inside the
/// userinfo belongs to the password, not to the query).
fn split_authority(rest: &str) -> (&str, &str, Option<&str>) {
    match rest.split_once('@') {
        Some((userinfo, after_at)) => match after_at.split_once('?') {
            Some((host_path, query)) => (userinfo, host_path, Some(query)),
            None => (userinfo, after_at, None),
        },
        None => match rest.split_once('?') {
            Some((host_path, query)) => ("", host_path, Some(query)),
            None => ("", rest, None),
        },
    }
}

/// Percent-decodes a URL component (`%XX` sequences). Invalid escapes are
/// left as-is; this is only used to recognize the `password` key, so a
/// conservative decode is sufficient.
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
        {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap();
            out.push(u8::from_str_radix(hex, 16).unwrap());
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Whether a decoded query parameter key names the password
/// (`password`, case-insensitive, after percent-decoding).
fn is_password_query_key(key: &str) -> bool {
    percent_decode(key).trim().eq_ignore_ascii_case("password")
}

/// Whether the userinfo (`user:password`) contains a password, i.e. a `:`
/// after percent-decoding (tokio-postgres decodes the userinfo before
/// splitting on `:`).
fn userinfo_has_password(userinfo: &str) -> bool {
    percent_decode(userinfo).contains(':')
}

/// Masks the password component of a connection URL so debug output never
/// leaks it: the `user:password@host` userinfo and `?password=...` query
/// parameters (key matched after percent-decoding, like `postgres::Config`).
/// URLs without a password are returned unchanged. Strings without a scheme
/// (e.g. a libpq key-value string, which is rejected for TimescaleDB
/// connections) still get any `password=...` token masked so a
/// misconfigured value cannot leak through debug output.
fn redact_url_password(url: &str) -> String {
    let Some((scheme, rest)) = split_scheme(url) else {
        return redact_key_value_password_tokens(url);
    };
    // Scheme present: structured URL redaction below.
    let (userinfo, host_path, query) = split_authority(rest);
    let authority = if rest.contains('@') {
        if userinfo_has_password(userinfo) {
            let user = userinfo.split(':').next().unwrap_or("");
            format!("{user}:<redacted>@{host_path}")
        } else {
            format!("{userinfo}@{host_path}")
        }
    } else {
        host_path.to_owned()
    };
    let mut result = format!("{scheme}://{authority}");
    if let Some(query) = query {
        let params = query
            .split('&')
            .map(|param| match param.split_once('=') {
                Some((key, _)) if is_password_query_key(key) => format!("{key}=<redacted>"),
                _ => param.to_owned(),
            })
            .collect::<Vec<_>>()
            .join("&");
        result.push('?');
        result.push_str(&params);
    }
    result
}

/// Debug safety net for scheme-less strings (libpq key-value form), which
/// are rejected as connection URLs but can still appear in a misconfigured
/// entry before validation runs: everything from the first `password` token
/// onward is masked, since quoted or whitespace-separated values would
/// otherwise leak.
fn redact_key_value_password_tokens(input: &str) -> String {
    let mut tokens = input.split_whitespace().peekable();
    let mut result = String::new();
    for token in tokens.by_ref() {
        let lower = token.to_ascii_lowercase();
        if lower == "password" || lower.starts_with("password=") {
            if !result.is_empty() {
                result.push(' ');
            }
            result.push_str("password=<redacted>");
            return result;
        }
        if !result.is_empty() {
            result.push(' ');
        }
        result.push_str(token);
    }
    result
}

/// Whether a connection URL embeds a password, either in the userinfo
/// (`user:password@host`) or as a `?password=...` query parameter (key
/// percent-decoded, like `postgres::Config` does for its own URL parsing).
/// Checked independently of whether the URL parses, so even malformed URLs
/// cannot slip a password through.
fn url_embeds_password(url: &str) -> bool {
    let Some((_, rest)) = split_scheme(url) else {
        return false;
    };
    let (userinfo, _, query) = split_authority(rest);
    if rest.contains('@') && userinfo_has_password(userinfo) {
        return true;
    }
    query.is_some_and(|query| {
        query.split('&').any(|param| {
            param
                .split_once('=')
                .is_some_and(|(key, _)| is_password_query_key(key))
        })
    })
}

/// Validates a connection URL: it must use one of the provider's allowed
/// schemes (`postgres`/`postgresql` for TimescaleDB, `http`/`https` for
/// InfluxDB 3). Scheme-less strings (e.g. libpq key-value form) are
/// rejected because their syntax is error-prone to screen for embedded
/// passwords.
fn validate_connection_url(
    name: &str,
    url: &str,
    allowed_schemes: &[&str],
) -> Result<(), DatabaseError> {
    let expected = allowed_schemes.join(" or ");
    match split_scheme(url) {
        Some((scheme, _))
            if allowed_schemes
                .iter()
                .any(|s| scheme.eq_ignore_ascii_case(s)) =>
        {
            Ok(())
        }
        _ => Err(DatabaseError::InvalidConnectionUrl {
            connection: name.to_owned(),
            expected,
        }),
    }
}

struct QuerySpec<'a> {
    table: &'a str,
    time_column: &'a str,
    value_columns: &'a [String],
    filters: &'a [(String, FilterValue)],
}

struct Observation {
    timestamp: DateTime<Utc>,
    values: Vec<Option<f32>>,
}

pub(crate) struct DatabaseSource {
    connection: Connection,
    table: String,
    time_column: String,
    value_columns: Vec<String>,
    filters: Vec<(String, FilterValue)>,
    query_interval: Option<Duration>,
}

impl std::fmt::Debug for DatabaseSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatabaseSource")
            .field("connection", &self.connection)
            .field("table", &self.table)
            .field("time_column", &self.time_column)
            .field("value_columns", &self.value_columns)
            .field("filters", &self.filters)
            .field("query_interval", &self.query_interval)
            .finish()
    }
}

impl DatabaseSource {
    pub fn new(
        config: &ConfigFile,
        connection: &str,
        table: &str,
        time_column: &str,
        columns: &[String],
        filters: Vec<(String, FilterValue)>,
        query_interval: Option<Duration>,
    ) -> Result<Self, DatabaseError> {
        for identifier in [table, time_column]
            .into_iter()
            .chain(columns.iter().map(String::as_str))
            .chain(filters.iter().map(|(column, _)| column.as_str()))
        {
            quote_identifier(identifier)?;
        }
        Ok(Self {
            connection: resolve_connection(config, connection)?,
            table: table.to_owned(),
            time_column: time_column.to_owned(),
            value_columns: columns.to_vec(),
            filters,
            query_interval,
        })
    }

    pub fn load_window(&self, window: TimeWindow) -> Result<Vec<RawSeries>, DatabaseError> {
        let spec = QuerySpec {
            table: &self.table,
            time_column: &self.time_column,
            value_columns: &self.value_columns,
            filters: &self.filters,
        };
        let observations = match self.connection.provider {
            Provider::Unsupported => Err(DatabaseError::UnsupportedProvider(
                "database feature disabled".into(),
            )),
            #[cfg(feature = "influx3")]
            Provider::InfluxDb3 => {
                let agent = ureq::Agent::new();
                query_in_windows(
                    window,
                    self.query_interval,
                    Duration::nanoseconds(1),
                    |from, to| query_influx(&agent, &self.connection, &spec, from, to),
                )
            }
            #[cfg(feature = "postgres")]
            Provider::TimescaleDb => {
                let mut client = connect_timescale(&self.connection)?;
                let statement = client
                    .prepare(&build_timescale_query(&spec)?)
                    .map_err(|_| DatabaseError::Request)?;
                let filters = bind_timescale_filters(spec.filters, &statement.params()[2..])?;
                query_in_windows(
                    window,
                    self.query_interval,
                    Duration::microseconds(1),
                    |from, to| query_timescale(&mut client, &statement, &spec, &filters, from, to),
                )
            }
        }?;
        Ok(observations_to_series(&self.value_columns, observations))
    }
}

impl crate::series_source::SeriesSource for DatabaseSource {
    fn load(
        &self,
        window: crate::series_source::LoadWindow,
    ) -> std::result::Result<Vec<RawSeries>, crate::series_source::SeriesLoadError> {
        let crate::series_source::LoadWindow::Window(window) = window else {
            return Err(crate::series_source::SeriesLoadError::Other(
                "Database input requires a timestamp grid".into(),
            ));
        };
        Ok(self.load_window(window)?)
    }

    fn is_timestamped(&self) -> bool {
        true
    }
}

fn query_in_windows(
    (mut from, to): TimeWindow,
    query_interval: Option<Duration>,
    precision: Duration,
    mut query: impl FnMut(DateTime<Utc>, DateTime<Utc>) -> Result<Vec<Observation>, DatabaseError>,
) -> Result<Vec<Observation>, DatabaseError> {
    let total = to - from;
    let mut width = query_interval.map_or(total, |interval| interval.min(total));
    let mut observations = Vec::new();
    while from < to {
        let duration = width.min(to - from);
        let end = from + duration;
        match query(from, end) {
            Ok(rows) => {
                observations.extend(rows);
                from = end;
            }
            Err(DatabaseError::QueryFileLimit) => {
                width = duration / 2;
                if width < precision {
                    return Err(DatabaseError::QueryFileLimitAtMinimum { from, to: end });
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(observations)
}

fn observations_to_series(columns: &[String], observations: Vec<Observation>) -> Vec<RawSeries> {
    let mut series = columns
        .iter()
        .map(|name| RawSeries {
            name: name.clone(),
            observations: Vec::with_capacity(observations.len()),
        })
        .collect::<Vec<_>>();
    for observation in observations {
        for (index, value) in observation.values.into_iter().enumerate() {
            series[index].observations.push(RawObservation {
                time: TimePoint::Timestamp(observation.timestamp),
                value,
            });
        }
    }
    series
}

pub fn load_config(path: &Path) -> Result<ConfigFile, DatabaseError> {
    let contents = std::fs::read_to_string(path).map_err(|source| DatabaseError::ReadConfig {
        path: path.into(),
        source,
    })?;
    toml::from_str(&contents).map_err(|_| DatabaseError::ParseConfig(path.into()))
}

fn resolve_connection(config: &ConfigFile, name: &str) -> Result<Connection, DatabaseError> {
    resolve_connection_with_env(config, name, &mut |variable| std::env::var(variable).ok())
}

fn resolve_connection_with_env(
    config: &ConfigFile,
    name: &str,
    environment: &mut dyn FnMut(&str) -> Option<String>,
) -> Result<Connection, DatabaseError> {
    let Some(connection) = config.connections.iter().find(|item| item.name == name) else {
        return Err(DatabaseError::UnknownConnection(name.to_owned()));
    };
    let provider = match connection.provider.to_ascii_lowercase().as_str() {
        #[cfg(feature = "influx3")]
        "influxdb3" | "influx" => Provider::InfluxDb3,
        #[cfg(not(feature = "influx3"))]
        "influxdb3" | "influx" => Provider::Unsupported,
        #[cfg(feature = "postgres")]
        "timescaledb" | "timescale" | "postgres" | "postgresql" => Provider::TimescaleDb,
        #[cfg(not(feature = "postgres"))]
        "timescaledb" | "timescale" | "postgres" | "postgresql" => Provider::Unsupported,
        _ => Provider::Unsupported,
    };
    if provider == Provider::Unsupported {
        return Err(DatabaseError::UnsupportedProvider(connection.name.clone()));
    }
    if connection.url.trim().is_empty() {
        return Err(DatabaseError::IncompleteConnection);
    }
    #[cfg(feature = "influx3")]
    let database = connection.database.clone().unwrap_or_default();
    #[cfg(feature = "influx3")]
    if provider == Provider::InfluxDb3 && database.trim().is_empty() {
        return Err(DatabaseError::IncompleteConnection);
    }
    #[cfg(all(feature = "influx3", feature = "postgres"))]
    if provider == Provider::InfluxDb3
        && connection
            .password_env
            .as_deref()
            .is_some_and(|v| !v.trim().is_empty())
    {
        return Err(DatabaseError::WrongProviderCredentialField {
            connection: connection.name.clone(),
            provider: "influxdb3",
            field: "password_env",
        });
    }
    #[cfg(all(feature = "influx3", feature = "postgres"))]
    if provider == Provider::TimescaleDb
        && connection
            .token_env
            .as_deref()
            .is_some_and(|v| !v.trim().is_empty())
    {
        return Err(DatabaseError::WrongProviderCredentialField {
            connection: connection.name.clone(),
            provider: "timescaledb",
            field: "token_env",
        });
    }
    // URL policy for every provider: only real URLs with an allowed scheme,
    // and never a password embedded in the URL — credentials come from the
    // environment variable named by the provider's `*_env` field.
    // Unsupported providers are rejected above, so these arms are only
    // reachable with a database feature enabled; the fallbacks keep the
    // no-feature build compiling.
    let (allowed_schemes, credential_field): (&[&str], &str) = match provider {
        #[cfg(feature = "influx3")]
        Provider::InfluxDb3 => (&["http", "https"], "token_env"),
        #[cfg(feature = "postgres")]
        Provider::TimescaleDb => (&["postgres", "postgresql"], "password_env"),
        #[allow(unreachable_patterns)]
        _ => (&[], "token_env"),
    };
    validate_connection_url(&connection.name, &connection.url, allowed_schemes)?;
    if url_embeds_password(&connection.url) {
        return Err(DatabaseError::PasswordInUrl {
            connection: connection.name.clone(),
            field: credential_field,
        });
    }
    #[cfg(feature = "influx3")]
    let token = if provider == Provider::InfluxDb3 {
        read_credential(
            &connection.name,
            connection.token_env.as_deref(),
            "token_env",
            environment,
        )?
    } else {
        String::new()
    };
    #[cfg(feature = "postgres")]
    let password = if provider == Provider::TimescaleDb {
        Some(read_credential(
            &connection.name,
            connection.password_env.as_deref(),
            "password_env",
            environment,
        )?)
    } else {
        None
    };
    Ok(Connection {
        provider,
        url: connection.url.clone(),
        #[cfg(feature = "influx3")]
        database,
        #[cfg(feature = "influx3")]
        token,
        #[cfg(feature = "postgres")]
        password,
    })
}

/// Reads a credential from the environment variable named by the config
/// field. The field is required and the variable must be set and non-empty.
fn read_credential(
    connection: &str,
    variable: Option<&str>,
    field: &'static str,
    environment: &mut dyn FnMut(&str) -> Option<String>,
) -> Result<String, DatabaseError> {
    let Some(variable) = variable.filter(|variable| !variable.trim().is_empty()) else {
        return Err(DatabaseError::MissingCredentialField {
            connection: connection.to_owned(),
            field,
        });
    };
    match environment(variable) {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(DatabaseError::MissingCredential {
            connection: connection.to_owned(),
            variable: variable.to_owned(),
        }),
    }
}

#[cfg(feature = "postgres")]
fn resolve_timescale_config(
    url: &str,
    password: Option<String>,
) -> Result<postgres::Config, DatabaseError> {
    let mut config = url
        .parse::<postgres::Config>()
        .map_err(|_| DatabaseError::Connection)?;
    if let Some(password) = password {
        config.password(password);
    }
    Ok(config)
}

fn quote_identifier(identifier: &str) -> Result<String, DatabaseError> {
    let parts = identifier.split('.').collect::<Vec<_>>();
    if parts
        .iter()
        .any(|part| part.trim().is_empty() || part.contains('\0'))
    {
        return Err(DatabaseError::InvalidIdentifier(identifier.to_owned()));
    }
    Ok(parts
        .into_iter()
        .map(|part| format!("\"{}\"", part.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join("."))
}

#[cfg(any(feature = "influx3", feature = "postgres"))]
fn build_select(spec: &QuerySpec<'_>, provider: Provider) -> Result<String, DatabaseError> {
    let table = quote_identifier(spec.table)?;
    let time = quote_identifier(spec.time_column)?;
    let time = match provider {
        Provider::Unsupported => {
            return Err(DatabaseError::UnsupportedProvider(
                "database feature disabled".into(),
            ));
        }
        #[cfg(feature = "influx3")]
        Provider::InfluxDb3 => time,
        #[cfg(feature = "postgres")]
        Provider::TimescaleDb => format!("CAST({time} AS TEXT)"),
    };
    let mut fields = vec![format!("{time} AS \"__timestral_time\"")];
    for (index, column) in spec.value_columns.iter().enumerate() {
        let column = quote_identifier(column)?;
        let column = match provider {
            Provider::Unsupported => {
                return Err(DatabaseError::UnsupportedProvider(
                    "database feature disabled".into(),
                ));
            }
            #[cfg(feature = "influx3")]
            Provider::InfluxDb3 => column,
            #[cfg(feature = "postgres")]
            Provider::TimescaleDb => format!("CAST({column} AS DOUBLE PRECISION)"),
        };
        fields.push(format!("{column} AS \"__timestral_value_{index}\""));
    }
    Ok(format!("SELECT {} FROM {table}", fields.join(", ")))
}

#[cfg(feature = "influx3")]
fn build_influx_query(spec: &QuerySpec<'_>) -> Result<(String, serde_json::Value), DatabaseError> {
    let mut query = build_select(spec, Provider::InfluxDb3)?;
    let mut clauses = vec![
        format!("{} >= $from", quote_identifier(spec.time_column)?),
        format!("{} < $to", quote_identifier(spec.time_column)?),
    ];
    let mut parameters = serde_json::Map::new();
    for (index, (column, value)) in spec.filters.iter().enumerate() {
        // Compare against the native type: the parameter is bound as a
        // typed JSON value, not as stringified text.
        clauses.push(format!("{} = $filter_{index}", quote_identifier(column)?));
        parameters.insert(format!("filter_{index}"), filter_value_json(value));
    }
    query.push_str(" WHERE ");
    query.push_str(&clauses.join(" AND "));
    query.push_str(&format!(
        " ORDER BY {} ASC",
        quote_identifier(spec.time_column)?
    ));
    parameters.insert("from".into(), serde_json::Value::String(String::new()));
    parameters.insert("to".into(), serde_json::Value::String(String::new()));
    Ok((query, serde_json::Value::Object(parameters)))
}

#[cfg(feature = "influx3")]
fn query_influx(
    agent: &ureq::Agent,
    connection: &Connection,
    spec: &QuerySpec<'_>,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Result<Vec<Observation>, DatabaseError> {
    let (query, mut params) = build_influx_query(spec)?;
    let params = params
        .as_object_mut()
        .ok_or(DatabaseError::InvalidResponse)?;
    params.insert("from".into(), serde_json::Value::String(from.to_rfc3339()));
    params.insert("to".into(), serde_json::Value::String(to.to_rfc3339()));
    let endpoint = format!("{}/api/v3/query_sql", connection.url.trim_end_matches('/'));
    let body = serde_json::json!({
        "db": connection.database,
        "q": query,
        "params": params,
        "format": "csv",
    });
    let mut request = agent
        .post(&endpoint)
        .set("Content-Type", "application/json");
    request = request.set("Authorization", &format!("Bearer {}", connection.token));
    let response = match request.send_json(body) {
        Ok(response) => response,
        Err(ureq::Error::Status(status, response)) => {
            return Err(if status == 500 && influx_file_limit(response) {
                DatabaseError::QueryFileLimit
            } else {
                DatabaseError::HttpStatus(status)
            });
        }
        Err(_) => return Err(DatabaseError::Request),
    };
    let body = response
        .into_string()
        .map_err(|_| DatabaseError::InvalidResponse)?;
    parse_influx_csv(&body, spec.value_columns.len())
}

#[cfg(feature = "influx3")]
fn influx_file_limit(response: ureq::Response) -> bool {
    let mut body = Vec::new();
    response
        .into_reader()
        .take(16 * 1024)
        .read_to_end(&mut body)
        .is_ok()
        && is_parquet_file_limit(&String::from_utf8_lossy(&body))
}

#[cfg(any(feature = "influx3", feature = "postgres"))]
fn is_parquet_file_limit(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        ("query would exceed file limit of ", "parquet files"),
        (
            "query would scan ",
            "parquet files, exceeding the file limit",
        ),
        (
            "query would process ",
            "parquet files, which exceeds the limit",
        ),
    ]
    .into_iter()
    .any(|(prefix, suffix)| {
        message
            .split_once(prefix)
            .and_then(|(_, tail)| tail.split_once(' '))
            .is_some_and(|(count, rest)| {
                !count.is_empty()
                    && count.bytes().all(|byte| byte.is_ascii_digit())
                    && rest.starts_with(suffix)
            })
    })
}

#[cfg(feature = "influx3")]
fn parse_influx_csv(body: &str, num_values: usize) -> Result<Vec<Observation>, DatabaseError> {
    let mut reader = csv::ReaderBuilder::new()
        .comment(Some(b'#'))
        .from_reader(body.as_bytes());
    let headers = reader
        .headers()
        .map_err(|_| DatabaseError::InvalidResponse)?
        .clone();
    if headers.is_empty() {
        return Ok(Vec::new());
    }
    let time_index = headers
        .iter()
        .position(|header| header == "__timestral_time")
        .ok_or(DatabaseError::InvalidResponse)?;
    let value_indices = (0..num_values)
        .map(|index| {
            headers
                .iter()
                .position(|header| header == format!("__timestral_value_{index}"))
                .ok_or(DatabaseError::InvalidResponse)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut rows = Vec::new();
    for row in reader.records() {
        let row = row.map_err(|_| DatabaseError::InvalidResponse)?;
        let timestamp =
            parse_db_timestamp(row.get(time_index).ok_or(DatabaseError::InvalidResponse)?)?;
        let values = value_indices
            .iter()
            .map(|index| {
                parse_optional_number(row.get(*index).ok_or(DatabaseError::InvalidResponse)?)
            })
            .collect::<Result<Vec<_>, _>>()?;
        rows.push(Observation { timestamp, values });
    }
    Ok(rows)
}

#[cfg(feature = "postgres")]
fn connect_timescale(connection: &Connection) -> Result<postgres::Client, DatabaseError> {
    let config = resolve_timescale_config(&connection.url, connection.password.clone())?;
    let tls = native_tls::TlsConnector::new().map_err(|_| DatabaseError::Connection)?;
    let connector = postgres_native_tls::MakeTlsConnector::new(tls);
    let mut client = config
        .connect(connector)
        .map_err(|_| DatabaseError::Connection)?;
    client
        .batch_execute("SET TIME ZONE 'UTC'")
        .map_err(|_| DatabaseError::Connection)?;
    Ok(client)
}

#[cfg(feature = "postgres")]
fn query_timescale(
    client: &mut postgres::Client,
    statement: &postgres::Statement,
    spec: &QuerySpec<'_>,
    filters: &[Box<dyn ToSql + Sync>],
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> Result<Vec<Observation>, DatabaseError> {
    let params = timescale_parameters(&from, &to, filters);
    let rows = client.query(statement, &params).map_err(|error| {
        if error.as_db_error().is_some_and(|error| {
            is_timescale_file_limit(error.code(), error.message())
                || error.detail().is_some_and(is_parquet_file_limit)
        }) {
            DatabaseError::QueryFileLimit
        } else {
            // Include the server message (e.g. "operator does not exist:
            // integer = text" on a type mismatch); postgres error messages
            // never contain parameter values.
            DatabaseError::RequestDetail(error.to_string())
        }
    })?;
    let mut observations = Vec::with_capacity(rows.len());
    for row in rows {
        let timestamp = row
            .try_get::<_, String>(0)
            .map_err(|_| DatabaseError::InvalidResponse)?;
        let timestamp = parse_db_timestamp(&timestamp)?;
        let values = (0..spec.value_columns.len())
            .map(|index| {
                row.try_get::<_, Option<f64>>(index + 1)
                    .map_err(|_| DatabaseError::InvalidResponse)
                    .and_then(|value| match value {
                        Some(value) if value.is_finite() && (value as f32).is_finite() => {
                            Ok(Some(value as f32))
                        }
                        Some(_) => Err(DatabaseError::InvalidResponse),
                        None => Ok(None),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        observations.push(Observation { timestamp, values });
    }
    Ok(observations)
}

#[cfg(feature = "postgres")]
fn is_timescale_file_limit(code: &SqlState, message: &str) -> bool {
    (code == &SqlState::CONFIGURATION_LIMIT_EXCEEDED
        && message.starts_with("temporary file size exceeds temp_file_limit ("))
        || is_parquet_file_limit(message)
}

#[cfg(feature = "postgres")]
fn bind_timescale_filters(
    filters: &[(String, FilterValue)],
    types: &[Type],
) -> Result<Vec<Box<dyn ToSql + Sync>>, DatabaseError> {
    filters
        .iter()
        .zip(types)
        .map(|((column, value), kind)| bind_timescale_filter(column, value, kind))
        .collect()
}

#[cfg(feature = "postgres")]
fn bind_timescale_filter(
    column: &str,
    value: &FilterValue,
    kind: &Type,
) -> Result<Box<dyn ToSql + Sync>, DatabaseError> {
    let out_of_range = || DatabaseError::FilterOutOfRange {
        column: column.to_owned(),
        expected: kind.clone(),
    };
    let parameter: Box<dyn ToSql + Sync> = match (value, kind) {
        (FilterValue::Integer(value), &Type::INT2) => {
            Box::new(i16::try_from(*value).map_err(|_| out_of_range())?)
        }
        (FilterValue::Integer(value), &Type::INT4) => {
            Box::new(i32::try_from(*value).map_err(|_| out_of_range())?)
        }
        (FilterValue::Integer(value), &Type::INT8) => Box::new(*value),
        (FilterValue::Float(value), &Type::FLOAT4) => {
            let narrowed = *value as f32;
            if value.is_finite()
                && (value.abs() > f64::from(f32::MAX) || (*value != 0.0 && narrowed == 0.0))
            {
                return Err(out_of_range());
            }
            Box::new(narrowed)
        }
        (FilterValue::Float(value), &Type::FLOAT8) => Box::new(*value),
        (FilterValue::Boolean(value), &Type::BOOL) => Box::new(*value),
        (FilterValue::Text(value), _) if <String as ToSql>::accepts(kind) => {
            Box::new(value.clone())
        }
        _ => {
            return Err(DatabaseError::FilterType {
                column: column.to_owned(),
                expected: kind.clone(),
            });
        }
    };
    Ok(parameter)
}

#[cfg(feature = "influx3")]
fn filter_value_json(value: &FilterValue) -> serde_json::Value {
    match value {
        FilterValue::Text(value) => serde_json::Value::String(value.clone()),
        FilterValue::Integer(value) => serde_json::Value::Number((*value).into()),
        FilterValue::Float(value) => serde_json::Number::from_f64(*value)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        FilterValue::Boolean(value) => serde_json::Value::Bool(*value),
    }
}

#[cfg(feature = "postgres")]
fn timescale_parameters<'a>(
    from: &'a DateTime<Utc>,
    to: &'a DateTime<Utc>,
    filters: &'a [Box<dyn ToSql + Sync>],
) -> Vec<&'a (dyn ToSql + Sync)> {
    let mut params: Vec<&(dyn ToSql + Sync)> = vec![from, to];
    params.extend(filters.iter().map(Box::as_ref));
    params
}

#[cfg(feature = "postgres")]
fn build_timescale_query(spec: &QuerySpec<'_>) -> Result<String, DatabaseError> {
    let mut query = build_select(spec, Provider::TimescaleDb)?;
    let mut clauses = vec![
        format!("{} >= $1", quote_identifier(spec.time_column)?),
        format!("{} < $2", quote_identifier(spec.time_column)?),
    ];
    for (column, _) in spec.filters {
        // Leave the placeholder uncast so PostgreSQL infers its type from the column.
        let placeholder = clauses.len() + 1;
        clauses.push(format!("{} = ${placeholder}", quote_identifier(column)?));
    }
    query.push_str(" WHERE ");
    query.push_str(&clauses.join(" AND "));
    query.push_str(&format!(
        " ORDER BY {} ASC",
        quote_identifier(spec.time_column)?
    ));
    Ok(query)
}

fn parse_db_timestamp(value: &str) -> Result<DateTime<Utc>, DatabaseError> {
    if let Ok(timestamp) = DateTime::parse_from_rfc3339(value) {
        return Ok(timestamp.with_timezone(&Utc));
    }
    // `%#z` accepts the offsets Postgres prints for timestamptz (`+00`,
    // `-07`) as well as `+0000`, `+00:00`, and `Z`; the fixed space separator
    // matches the `CAST(time AS TEXT)` output of the TimescaleDB query.
    for format in ["%Y-%m-%d %H:%M:%S%.f%#z", "%Y-%m-%dT%H:%M:%S%.f%#z"] {
        if let Ok(timestamp) = DateTime::parse_from_str(value, format) {
            return Ok(timestamp.with_timezone(&Utc));
        }
    }
    for format in ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"] {
        if let Ok(timestamp) = NaiveDateTime::parse_from_str(value, format) {
            return Ok(Utc.from_utc_datetime(&timestamp));
        }
    }
    Err(DatabaseError::InvalidResponse)
}

#[cfg(feature = "influx3")]
fn parse_optional_number(value: &str) -> Result<Option<f32>, DatabaseError> {
    if value.is_empty() || value.eq_ignore_ascii_case("null") {
        return Ok(None);
    }
    let value = value
        .parse::<f32>()
        .map_err(|_| DatabaseError::InvalidResponse)?;
    if !value.is_finite() {
        return Err(DatabaseError::InvalidResponse);
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::DatabaseError;
    #[cfg(all(feature = "influx3", feature = "postgres"))]
    use super::Provider;
    #[cfg(any(feature = "influx3", feature = "postgres"))]
    use super::QuerySpec;
    #[cfg(any(feature = "influx3", feature = "postgres"))]
    use super::is_parquet_file_limit;
    #[cfg(feature = "postgres")]
    use super::{SqlState, build_timescale_query, is_timescale_file_limit};
    #[cfg(feature = "influx3")]
    use super::{build_influx_query, parse_influx_csv};
    use super::{parse_db_timestamp, query_in_windows, quote_identifier};
    use chrono::Duration;
    #[cfg(feature = "influx3")]
    use std::io::{Read, Write};
    #[cfg(feature = "influx3")]
    use std::net::TcpListener;
    #[cfg(feature = "influx3")]
    use std::thread;

    #[test]
    #[cfg(feature = "influx3")]
    fn builds_quoted_sql_and_parameterized_influx_filters() {
        let columns = vec!["temperature".to_owned()];
        let filters = [(
            "entity_id".to_owned(),
            super::FilterValue::Text("kitchen=west".to_owned()),
        )];
        let spec = QuerySpec {
            table: "home.measurements",
            time_column: "time",
            value_columns: &columns,
            filters: &filters,
        };
        let (query, params) = build_influx_query(&spec).unwrap();

        assert!(query.contains("FROM \"home\".\"measurements\""));
        assert!(query.contains("\"entity_id\" = $filter_0"));
        assert_eq!(params["filter_0"], "kitchen=west");
        assert!(query.contains("$from"));
        assert!(query.contains("$to"));
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn binds_typed_influx_filter_values_as_native_json() {
        let columns = vec!["value".to_owned()];
        let filters = [
            (
                "sensor".to_owned(),
                super::FilterValue::Text("kitchen".to_owned()),
            ),
            ("zone".to_owned(), super::FilterValue::Integer(7)),
            ("gain".to_owned(), super::FilterValue::Float(1.5)),
            ("active".to_owned(), super::FilterValue::Boolean(true)),
        ];
        let spec = QuerySpec {
            table: "measurements",
            time_column: "time",
            value_columns: &columns,
            filters: &filters,
        };
        let (query, params) = build_influx_query(&spec).unwrap();
        // No CAST on filter columns; the comparison is typed via the param.
        assert!(query.contains("\"sensor\" = $filter_0"));
        assert!(query.contains("\"zone\" = $filter_1"));
        assert!(query.contains("\"gain\" = $filter_2"));
        assert!(query.contains("\"active\" = $filter_3"));
        assert!(!query.contains("CAST(\"zone\""));
        assert_eq!(params["filter_0"], serde_json::json!("kitchen"));
        assert_eq!(params["filter_1"], serde_json::json!(7));
        assert_eq!(params["filter_2"], serde_json::json!(1.5));
        assert_eq!(params["filter_3"], serde_json::json!(true));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn binds_typed_timescale_filters_without_text_cast() {
        use postgres::types::Type;
        let columns = vec!["value".to_owned()];
        let filters = [
            (
                "sensor".to_owned(),
                super::FilterValue::Text("kitchen".to_owned()),
            ),
            ("zone".to_owned(), super::FilterValue::Integer(7)),
            ("gain".to_owned(), super::FilterValue::Float(1.5)),
            ("active".to_owned(), super::FilterValue::Boolean(true)),
        ];
        let spec = QuerySpec {
            table: "measurements",
            time_column: "time",
            value_columns: &columns,
            filters: &filters,
        };
        let query = build_timescale_query(&spec).unwrap();
        assert!(query.contains("\"sensor\" = $3"));
        assert!(query.contains("\"zone\" = $4"));
        assert!(query.contains("\"gain\" = $5"));
        assert!(query.contains("\"active\" = $6"));
        assert!(!query.contains("CAST(\"zone\""));

        let from = parse_db_timestamp("2026-01-02T00:00:00Z").unwrap();
        let to = from + Duration::hours(1);
        // These are the types PostgreSQL can infer from the filter columns.
        let expected_types = [Type::TEXT, Type::INT4, Type::FLOAT4, Type::BOOL];
        let bound = super::bind_timescale_filters(&filters, &expected_types).unwrap();
        let params = super::timescale_parameters(&from, &to, &bound);
        assert_eq!(params.len(), 6);
        for (param, kind) in params[2..].iter().zip(expected_types) {
            let mut encoded = Default::default();
            param.to_sql_checked(&kind, &mut encoded).unwrap();
        }
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn serializes_timescale_numeric_filters_at_the_inferred_width() {
        use super::FilterValue::{Float, Integer};
        use postgres::types::Type;

        for (kind, value, expected) in [
            (Type::INT2, Integer(2), &2_i16.to_be_bytes()[..]),
            (Type::INT4, Integer(2), &2_i32.to_be_bytes()[..]),
            (Type::INT8, Integer(2), &2_i64.to_be_bytes()[..]),
            (Type::INT8, Integer(i64::MAX), &i64::MAX.to_be_bytes()[..]),
            (Type::FLOAT4, Float(1.1), &1.1_f32.to_be_bytes()[..]),
            (Type::FLOAT8, Float(1.1), &1.1_f64.to_be_bytes()[..]),
        ] {
            let parameter = super::bind_timescale_filter("value", &value, &kind).unwrap();
            let mut encoded = Default::default();
            parameter.to_sql_checked(&kind, &mut encoded).unwrap();
            assert_eq!(&encoded[..], expected);
        }
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn reports_timescale_filter_range_and_type_errors() {
        use super::FilterValue::{Float, Integer, Text};
        use postgres::types::Type;

        for (kind, value) in [
            (Type::INT2, Integer(i64::from(i16::MAX) + 1)),
            (Type::INT4, Integer(i64::from(i32::MIN) - 1)),
            (Type::FLOAT4, Float(f64::MAX)),
            (Type::FLOAT4, Float(f64::MIN_POSITIVE)),
        ] {
            let error = super::bind_timescale_filter("sensor_id", &value, &kind).unwrap_err();
            assert!(
                matches!(error, DatabaseError::FilterOutOfRange { column, expected }
                if column == "sensor_id" && expected == kind)
            );
        }
        let error =
            super::bind_timescale_filter("sensor_id", &Text("2".into()), &Type::INT4).unwrap_err();
        assert!(
            matches!(error, DatabaseError::FilterType { column, expected }
            if column == "sensor_id" && expected == Type::INT4)
        );
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn builds_a_parameterized_timescale_query_and_casts_values() {
        let columns = vec!["temperature".to_owned()];
        let filters = [(
            "entity_id".to_owned(),
            super::FilterValue::Text("kitchen".to_owned()),
        )];
        let spec = QuerySpec {
            table: "public.measurements",
            time_column: "recorded_at",
            value_columns: &columns,
            filters: &filters,
        };
        let query = build_timescale_query(&spec).unwrap();

        assert!(query.contains("CAST(\"recorded_at\" AS TEXT)"));
        assert!(query.contains("CAST(\"temperature\" AS DOUBLE PRECISION)"));
        assert!(query.contains("\"entity_id\" = $3"));
        assert!(query.contains("ORDER BY \"recorded_at\" ASC"));
        assert!(query.contains("\"recorded_at\" >= $1 AND \"recorded_at\" < $2"));
        let grid = crate::series::GridSpec::from_window(
            "2000-01-01T00:00:00Z",
            "2000-01-01T00:03:01Z",
            "1m",
        )
        .unwrap()
        .0;
        let (_, window) = crate::series::RasterOptions::for_input(
            Some(&grid),
            crate::series::Aggregation::default(),
            Some("30s"),
        )
        .unwrap();
        let (from, to) = window.unwrap();
        use postgres::types::Type;
        let bound = super::bind_timescale_filters(&filters, &[Type::TEXT]).unwrap();
        let params = super::timescale_parameters(&from, &to, &bound);
        assert_eq!(params.len(), 3);
        for ((parameter, kind), expected) in params
            .iter()
            .zip([Type::TIMESTAMPTZ, Type::TIMESTAMPTZ, Type::TEXT])
            .zip([
                &(-30_000_000_i64).to_be_bytes()[..],
                &180_000_000_i64.to_be_bytes(),
                b"kitchen",
            ])
        {
            let mut encoded = Default::default();
            parameter.to_sql_checked(&kind, &mut encoded).unwrap();
            assert_eq!(&encoded[..], expected);
        }
    }

    #[test]
    #[cfg(all(feature = "influx3", feature = "csv"))]
    fn prepares_equal_target_and_covariate_buffers_from_csv_and_influx() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let targets = [
                influx_exchange_response(
                    &listener,
                    500,
                    "Query would exceed file limit of 432 parquet files.",
                ),
                influx_exchange_response(
                    &listener,
                    500,
                    "Query would scan 500 Parquet files, exceeding the file limit.",
                ),
                influx_exchange(&listener, "2026-01-01T23:59:30Z,2\n"),
                influx_exchange(
                    &listener,
                    "2026-01-02T00:00:15Z,6\n2026-01-02T00:00:45Z,6\n",
                ),
                influx_exchange(&listener, "2026-01-02T00:01:10Z,\n2026-01-02T00:01:40Z,8\n"),
                influx_exchange(&listener, "2026-01-02T00:02:00Z,10\n"),
            ];
            let pv_before_one =
                "2026-01-01T23:59:30Z,10\n2026-01-02T00:00:15Z,20\n2026-01-02T00:00:45Z,20\n";
            let pv_after_one =
                "2026-01-02T00:01:10Z,null\n2026-01-02T00:01:40Z,40\n2026-01-02T00:02:00Z,50\n";
            let covariate = influx_exchange(&listener, &format!("{pv_before_one}{pv_after_one}"));
            let mixed_covariate = [
                influx_exchange_response(&listener, 200, ""),
                influx_exchange(&listener, pv_before_one),
            ];
            let live = [
                influx_exchange(
                    &listener,
                    "2026-01-01T23:59:30Z,2\n2026-01-02T00:00:15Z,6\n",
                ),
                influx_exchange(&listener, pv_before_one),
            ];
            (targets, covariate, mixed_covariate, live)
        });
        // SAFETY: this variable name is unique to this test, so parallel tests cannot race on it.
        unsafe { std::env::set_var("TIMESTRAL_TEST_INFLUX_TOKEN_BUFFERS", "test-token") };
        let config: super::ConfigFile = toml::from_str(&format!(
            r#"
[[connections]]
name = "influx"
provider = "influxdb3"
url = "http://{address}"
database = "metrics"
token_env = "TIMESTRAL_TEST_INFLUX_TOKEN_BUFFERS"

[[connections]]
name = "solar-db"
provider = "influxdb3"
url = "http://{address}"
database = "solar"
token_env = "TIMESTRAL_TEST_INFLUX_TOKEN_BUFFERS"

[covariates.pv]
connection = "solar-db"
table = "measurements"
filters = {{ entity_id = "pv" }}
fill = "linear"
max_hold = "2m"

[covariates.pv_chunked]
connection = "solar-db"
table = "measurements"
filters = {{ entity_id = "pv" }}
fill = "linear"
max_hold = "2m"
query_interval = "90s"
"#
        ))
        .unwrap();
        let prepare = |input: Option<&str>, target: &str, covariate: &str, mode| {
            let request = crate::ForecastConfig {
                input: input.map(std::path::PathBuf::from),
                horizon: crate::HorizonSpec::Duration(std::time::Duration::from_secs(120)),
                headers: input.is_some(),
                model_dir: None,
                variant: None,
                backend: None,
                aggregation: crate::Aggregation::TimeWeightedMean,
                values: vec![crate::parse_series_arg(target).unwrap()],
                covariates: vec![crate::parse_series_arg(covariate).unwrap()],
                known_covariates: Vec::new(),
                data_sources: crate::SeriesSourceMap::new(),
                source: crate::SourceOptions {
                    config_path: None,
                    connection: None,
                    time_column: Some("time".into()),
                    value_column: Some("value".into()),
                    from: Some("2026-01-02T00:00:00Z".into()),
                    to: Some(match mode {
                        crate::ForecastMode::Backtest => "2026-01-02T00:03:01Z".into(),
                        crate::ForecastMode::Live => "2026-01-02T00:01:00Z".into(),
                    }),
                    step: Some("1m".into()),
                    timezone: None,
                    fill: None,
                    max_fill_gap: None,
                },
            };
            crate::prepare_inputs_with_config(&request, Some(&config), mode).unwrap()
        };
        let influx_target = "target={connection='influx',table='measurements',filters={entity_id='kitchen'},fill='linear'}";
        let database = prepare(None, influx_target, "pv", crate::ForecastMode::Backtest);
        let csv = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../timestral-cli/tests/fixtures/irregular.csv"
        );
        let csv_inputs = |covariate| {
            prepare(
                Some(csv),
                "target={value_column='target',time_column='time',fill='linear'}",
                covariate,
                crate::ForecastMode::Backtest,
            )
        };
        let csv_result = csv_inputs("pv={value_column='pv',fill='linear',max_hold='2m'}");
        let chunked_csv_result = csv_inputs("pv_chunked");
        for result in [&csv_result, &chunked_csv_result] {
            assert_eq!(database.targets, result.targets);
            assert_eq!(database.past_covariates, result.past_covariates);
            assert_eq!(database.target_filled, result.target_filled);
            assert_eq!(database.target_actual, result.target_actual);
        }
        assert_eq!(database.targets.values, [5.0]);
        assert_eq!(database.past_covariates.as_ref().unwrap().values, [17.5]);

        let live = prepare(None, influx_target, "pv", crate::ForecastMode::Live);
        assert_eq!(database.targets, live.targets);
        assert_eq!(database.past_covariates, live.past_covariates);
        assert!(live.target_actual.is_empty());

        let (targets, covariate, mixed_covariate, live_queries) = server.join().unwrap();
        let assert_request = |request: &serde_json::Value, db, filter, from: &str, to: &str| {
            assert_eq!(request["db"], db);
            assert_eq!(request["params"]["filter_0"], filter);
            assert!(request["params"].get("filter_1").is_none());
            assert_eq!(
                request["params"]["from"],
                parse_db_timestamp(from).unwrap().to_rfc3339()
            );
            assert_eq!(
                request["params"]["to"],
                parse_db_timestamp(to).unwrap().to_rfc3339()
            );
            assert_eq!(request["format"], "csv");
            assert!(
                request["q"]
                    .as_str()
                    .unwrap()
                    .contains("\"time\" >= $from AND \"time\" < $to")
            );
            assert!(
                request["q"]
                    .as_str()
                    .unwrap()
                    .contains("\"value\" AS \"__timestral_value_0\"")
            );
            assert!(request["q"].as_str().unwrap().contains("$filter_0"));
        };
        let times = [
            "2026-01-01T23:58:00Z",
            "2026-01-01T23:59:00Z",
            "2026-01-01T23:59:30Z",
            "2026-01-02T00:00:00Z",
            "2026-01-02T00:01:00Z",
            "2026-01-02T00:02:00Z",
            "2026-01-02T00:02:30Z",
            "2026-01-02T00:03:00Z",
        ];
        for (request, (from, to)) in
            targets
                .iter()
                .zip([(1, 7), (1, 4), (1, 3), (3, 4), (4, 5), (5, 7)])
        {
            assert_request(request, "metrics", "kitchen", times[from], times[to]);
        }
        assert_request(&covariate, "solar", "pv", times[0], times[4]);
        assert_eq!(targets[0]["q"], covariate["q"]);
        for (request, (from, to)) in mixed_covariate.iter().zip([(0, 2), (2, 4)]) {
            assert_request(request, "solar", "pv", times[from], times[to]);
            assert_eq!(request["q"], covariate["q"]);
        }
        assert_request(&live_queries[0], "metrics", "kitchen", times[1], times[4]);
        assert_request(&live_queries[1], "solar", "pv", times[0], times[4]);
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn does_not_retry_an_unrelated_influx_http_500() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            influx_exchange_response(&listener, 500, "Internal error containing test-token")
        });
        // SAFETY: this variable name is unique to this test, so parallel tests cannot race on it.
        unsafe { std::env::set_var("TIMESTRAL_TEST_INFLUX_TOKEN_HTTP500", "test-token") };
        let config = toml::from_str(&format!(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://{address}'\ndatabase = 'metrics'\ntoken_env = 'TIMESTRAL_TEST_INFLUX_TOKEN_HTTP500'"
        ))
        .unwrap();
        let columns = ["value".to_owned()];
        let source = super::DatabaseSource::new(
            &config,
            "influx",
            "sensors",
            "time",
            &columns,
            vec![],
            Some(Duration::hours(1)),
        )
        .unwrap();
        let from = parse_db_timestamp("2026-01-02T00:00:00Z").unwrap();
        let error = source
            .load_window((from, from + Duration::hours(2)))
            .unwrap_err();
        assert!(matches!(error, DatabaseError::HttpStatus(500)));
        assert_eq!(error.to_string(), "Database returned HTTP status 500");
        assert_eq!(
            server.join().unwrap()["params"]["to"],
            "2026-01-02T01:00:00+00:00"
        );
    }

    #[test]
    fn a_later_file_limit_reduces_the_remaining_query_windows() {
        let start = parse_db_timestamp("2026-01-02T00:00:00Z").unwrap();
        let mut windows = Vec::new();
        let observations = query_in_windows(
            (start, start + Duration::seconds(9)),
            Some(Duration::seconds(4)),
            Duration::microseconds(1),
            |from, to| {
                let offsets = ((from - start).num_seconds(), (to - start).num_seconds());
                windows.push(offsets);
                if offsets == (4, 8) {
                    Err(DatabaseError::QueryFileLimit)
                } else {
                    Ok(Vec::new())
                }
            },
        )
        .unwrap();
        assert!(observations.is_empty());
        assert_eq!(windows, [(0, 4), (4, 8), (4, 6), (6, 8), (8, 9)]);
    }

    #[test]
    fn stops_splitting_at_the_database_timestamp_resolution() {
        let start = parse_db_timestamp("2026-01-02T00:00:00Z").unwrap();
        for precision in [Duration::nanoseconds(1), Duration::microseconds(1)] {
            let mut windows = Vec::new();
            let error = query_in_windows(
                (start, start + precision * 3),
                None,
                precision,
                |from, to| {
                    windows.push((from, to));
                    Err(DatabaseError::QueryFileLimit)
                },
            );
            assert!(
                matches!(error, Err(DatabaseError::QueryFileLimitAtMinimum { from, to }) if from == start && (to - from) == precision * 3 / 2)
            );
            assert_eq!(
                windows,
                [
                    (start, start + precision * 3),
                    (start, start + precision * 3 / 2)
                ]
            );
        }
    }

    #[test]
    #[cfg(any(feature = "influx3", feature = "postgres"))]
    fn classifies_specific_database_file_limit_messages_only() {
        assert!(is_parquet_file_limit(
            "Error while planning query: Query would process 432 parquet files, which exceeds the limit of 100."
        ));
        assert!(!is_parquet_file_limit("Parquet files failed to load"));
        assert!(!is_parquet_file_limit(
            "Query would exceed file limit of 5 open descriptors"
        ));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn classifies_timescale_file_limit_messages_only() {
        let message = "temporary file size exceeds temp_file_limit (1024kB)";
        assert!(is_timescale_file_limit(
            &SqlState::CONFIGURATION_LIMIT_EXCEEDED,
            message
        ));
        assert!(!is_timescale_file_limit(
            &SqlState::CONFIGURATION_LIMIT_EXCEEDED,
            "another configuration limit exceeded"
        ));
        assert!(!is_timescale_file_limit(&SqlState::QUERY_CANCELED, message));
    }

    #[cfg(all(feature = "influx3", feature = "csv"))]
    fn influx_exchange(listener: &TcpListener, rows: &str) -> serde_json::Value {
        let response = format!("__timestral_time,__timestral_value_0\n{rows}");
        influx_exchange_response(listener, 200, &response)
    }

    #[cfg(feature = "influx3")]
    fn influx_exchange_response(
        listener: &TcpListener,
        status: u16,
        response: &str,
    ) -> serde_json::Value {
        influx_exchange_with_auth(listener, status, response, Some("test-token"))
    }

    #[cfg(feature = "influx3")]
    fn influx_exchange_with_auth(
        listener: &TcpListener,
        status: u16,
        response: &str,
        expected_token: Option<&str>,
    ) -> serde_json::Value {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut request = Vec::new();
        let mut buffer = [0; 4096];
        let (header_end, content_length) = loop {
            let bytes_read = stream.read(&mut buffer).unwrap();
            assert_ne!(bytes_read, 0);
            request.extend_from_slice(&buffer[..bytes_read]);
            if let Some(header_end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&request[..header_end]);
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length: ")
                            .and_then(|length| length.parse::<usize>().ok())
                    })
                    .unwrap();
                if request.len() >= header_end + 4 + content_length {
                    break (header_end, content_length);
                }
            }
        };
        write!(
            stream,
            "HTTP/1.1 {status} Mock response\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            response.len(),
            response
        )
        .unwrap();
        let headers = String::from_utf8_lossy(&request[..header_end]);
        assert!(headers.starts_with("POST /api/v3/query_sql HTTP/1.1"));
        let authorization = headers.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("authorization")
                .then_some(value.trim())
        });
        let expected_authorization = expected_token.map(|token| format!("Bearer {token}"));
        assert_eq!(authorization, expected_authorization.as_deref());
        let body = &request[header_end + 4..header_end + 4 + content_length];
        serde_json::from_slice(body).unwrap()
    }

    #[test]
    fn quotes_identifiers_and_rejects_empty_qualified_parts() {
        assert_eq!(
            quote_identifier("schema.table").unwrap(),
            "\"schema\".\"table\""
        );
        assert_eq!(quote_identifier("a\"b").unwrap(), "\"a\"\"b\"");
        assert!(matches!(
            quote_identifier("schema."),
            Err(DatabaseError::InvalidIdentifier(_))
        ));
    }

    #[test]
    fn parses_postgres_timestamptz_output() {
        // Postgres prints timestamptz offsets without a colon (`+00`, `-07`);
        // RFC 3339 requires `+00:00`, so these need the `%#z` fallback.
        for (input, expected) in [
            (
                "2025-10-30 13:34:29.034+00",
                "2025-10-30T13:34:29.034+00:00",
            ),
            // Offsets are converted to UTC: 13:34 at -07:00 is 20:34 UTC.
            (
                "2025-10-30 13:34:29.034-07",
                "2025-10-30T20:34:29.034+00:00",
            ),
            ("2025-10-30 13:34:29+0530", "2025-10-30T08:04:29+00:00"),
            (
                "2025-10-30 13:34:29.034+00:00",
                "2025-10-30T13:34:29.034+00:00",
            ),
            (
                "2025-10-30T13:34:29.034+00",
                "2025-10-30T13:34:29.034+00:00",
            ),
            // Naive timestamps are read as UTC, as before.
            ("2025-10-30 13:34:29.034", "2025-10-30T13:34:29.034+00:00"),
            // RFC 3339 (InfluxDB 3 CSV) stays on the fast path.
            ("2026-01-02T03:04:05Z", "2026-01-02T03:04:05+00:00"),
        ] {
            assert_eq!(parse_db_timestamp(input).unwrap().to_rfc3339(), expected);
        }
        assert!(parse_db_timestamp("not a timestamp").is_err());
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn parses_steps_timestamps_and_influx_csv() {
        assert_eq!(
            parse_db_timestamp("2026-01-02T03:04:05Z")
                .unwrap()
                .to_rfc3339(),
            "2026-01-02T03:04:05+00:00"
        );
        let rows = parse_influx_csv(
            "#datatype,string,double\n__timestral_time,__timestral_value_0\n2026-01-02T03:04:05Z,4.5\n",
            1,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].values, vec![Some(4.5)]);
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn resolves_token_from_the_configured_environment_variable() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = 'MY_TOKEN_VAR'",
        )
        .unwrap();
        let connection = super::resolve_connection_with_env(&config, "influx", &mut |variable| {
            assert_eq!(variable, "MY_TOKEN_VAR");
            Some("environment-token".to_owned())
        })
        .unwrap();
        assert_eq!(connection.token, "environment-token");
        // The resolved credential must never appear in debug output.
        assert!(!format!("{connection:?}").contains("environment-token"));
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn rejects_influx_connection_without_token_env_or_set_variable() {
        let missing_field: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&missing_field, "influx", &mut |_| None),
            Err(DatabaseError::MissingCredentialField {
                field: "token_env",
                ..
            })
        ));

        let empty_field: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = '  '",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&empty_field, "influx", &mut |_| None),
            Err(DatabaseError::MissingCredentialField {
                field: "token_env",
                ..
            })
        ));

        let unset_variable: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = 'UNSET_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&unset_variable, "influx", &mut |_| None),
            Err(DatabaseError::MissingCredential { variable, .. }) if variable == "UNSET_VAR"
        ));
        assert!(matches!(
            super::resolve_connection_with_env(&unset_variable, "influx", &mut |_| {
                Some(String::new())
            }),
            Err(DatabaseError::MissingCredential { variable, .. }) if variable == "UNSET_VAR"
        ));
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn sends_token_from_the_named_environment_variable() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let response = "__timestral_time,__timestral_value_0\n";
            influx_exchange_with_auth(&listener, 200, response, Some("environment-token"))
        });
        let config: super::ConfigFile = toml::from_str(&format!(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://{address}'\ndatabase = 'metrics'\ntoken_env = 'MY_TOKEN_VAR'"
        ))
        .unwrap();
        let columns = ["value".to_owned()];
        let from = parse_db_timestamp("2026-01-02T00:00:00Z").unwrap();
        let spec = QuerySpec {
            table: "sensors",
            time_column: "time",
            value_columns: &columns,
            filters: &[],
        };
        let to = from + Duration::minutes(1);
        let connection = super::resolve_connection_with_env(&config, "influx", &mut |variable| {
            assert_eq!(variable, "MY_TOKEN_VAR");
            Some("environment-token".to_owned())
        })
        .unwrap();
        super::query_influx(&ureq::Agent::new(), &connection, &spec, from, to).unwrap();
        let request = server.join().unwrap();
        assert_eq!(request["db"], "metrics");
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn resolves_timescale_password_from_the_configured_environment_variable() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'\npassword_env = 'MY_PASSWORD_VAR'",
        )
        .unwrap();
        let connection =
            super::resolve_connection_with_env(&config, "timescale", &mut |variable| {
                assert_eq!(variable, "MY_PASSWORD_VAR");
                Some("environment-password".to_owned())
            })
            .unwrap();
        assert_eq!(connection.password.as_deref(), Some("environment-password"));
        assert!(!format!("{connection:?}").contains("environment-password"));

        let resolved =
            super::resolve_timescale_config(&connection.url, connection.password).unwrap();
        assert_eq!(
            resolved.get_password(),
            Some(b"environment-password".as_slice())
        );
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_timescale_connection_with_missing_or_unset_password_env() {
        let missing_field: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&missing_field, "timescale", &mut |_| None),
            Err(DatabaseError::MissingCredentialField {
                field: "password_env",
                ..
            })
        ));

        let unset_variable: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'\npassword_env = 'UNSET_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&unset_variable, "timescale", &mut |_| None),
            Err(DatabaseError::MissingCredential { variable, .. }) if variable == "UNSET_VAR"
        ));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_timescale_connection_with_empty_password_env_variable() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'\npassword_env = 'EMPTY_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&config, "timescale", &mut |_| Some(String::new())),
            Err(DatabaseError::MissingCredential { variable, .. }) if variable == "EMPTY_VAR"
        ));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_timescale_connection_with_password_in_url() {
        let with_password: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user:url-password@localhost/metrics'\npassword_env = 'MY_PASSWORD_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&with_password, "timescale", &mut |_| {
                Some("environment-password".to_owned())
            }),
            Err(DatabaseError::PasswordInUrl { connection, .. }) if connection == "timescale"
        ));
        // The URL password must not leak through debug output either.
        let config: super::ConfigFile = with_password;
        assert!(!format!("{config:?}").contains("url-password"));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_url_password_without_user() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgres://:secret@host/db'\npassword_env = 'MY_PASSWORD_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&config, "timescale", &mut |_| {
                Some("environment-password".to_owned())
            }),
            Err(DatabaseError::PasswordInUrl { connection, .. }) if connection == "timescale"
        ));
        assert!(!format!("{config:?}").contains("secret"));
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_password_in_url_query_parameter() {
        for url in [
            "postgresql://host/db?password=secret",
            "postgresql://host:5432/db?sslmode=require&password=s3cret",
            "postgresql://user:pw@host/db?password=other",
        ] {
            let config: super::ConfigFile = toml::from_str(&format!(
                "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = '{url}'\npassword_env = 'MY_PASSWORD_VAR'"
            ))
            .unwrap();
            assert!(
                matches!(
                    super::resolve_connection_with_env(&config, "timescale", &mut |_| {
                        Some("environment-password".to_owned())
                    }),
                    Err(DatabaseError::PasswordInUrl { connection, .. }) if connection == "timescale"
                ),
                "expected PasswordInUrl for {url}"
            );
            let redacted = format!("{config:?}");
            assert!(!redacted.contains("secret"));
            assert!(!redacted.contains("s3cret"));
            assert!(!redacted.contains("other"));
            assert!(!redacted.contains("pw"));
        }
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn rejects_non_url_timescale_connection_strings() {
        // libpq key-value strings are rejected outright: their syntax is too
        // error-prone to reliably screen for embedded passwords.
        for url in [
            "host=localhost password=secret dbname=metrics",
            "host=localhost dbname=metrics",
            "not-a-postgres-url",
            "postgresql+psycopg://user@host/db",
        ] {
            let config: super::ConfigFile = toml::from_str(&format!(
                "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = '{url}'\npassword_env = 'MY_PASSWORD_VAR'"
            ))
            .unwrap();
            assert!(
                matches!(
                    super::resolve_connection_with_env(&config, "timescale", &mut |_| {
                        Some("environment-password".to_owned())
                    }),
                    Err(DatabaseError::InvalidConnectionUrl { connection, .. }) if connection == "timescale"
                ),
                "expected InvalidConnectionUrl for {url}"
            );
            // Even a key-value string with a password must not leak it via Debug.
            assert!(!format!("{config:?}").contains("secret"));
        }
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn defers_timescale_url_parsing_until_connection() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://not a url with spaces'\npassword_env = 'MY_PASSWORD_VAR'",
        )
        .unwrap();
        let connection = super::resolve_connection_with_env(&config, "timescale", &mut |_| {
            Some("environment-password".to_owned())
        })
        .unwrap();

        // The scheme check passes, but the URL itself is malformed: parsing
        // is deferred until the connection attempt.
        assert_eq!(connection.url, "postgresql://not a url with spaces");
        assert!(matches!(
            super::connect_timescale(&connection),
            Err(DatabaseError::Connection)
        ));
    }

    #[test]
    #[cfg(all(feature = "influx3", feature = "postgres"))]
    fn resolves_named_toml_connections_for_both_providers() {
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost:8181'\ndatabase = 'metrics'\ntoken_env = 'INFLUX_TOKEN_VAR'\n\n[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'\npassword_env = 'TIMESCALE_PASSWORD_VAR'\n",
        )
        .unwrap();
        let influx = super::resolve_connection_with_env(&config, "influx", &mut |variable| {
            assert_eq!(variable, "INFLUX_TOKEN_VAR");
            Some("influx-token".to_owned())
        })
        .unwrap();
        assert_eq!(influx.provider, Provider::InfluxDb3);
        assert_eq!(influx.database, "metrics");
        assert_eq!(influx.token, "influx-token");
        let timescale = super::resolve_connection_with_env(&config, "timescale", &mut |variable| {
            assert_eq!(variable, "TIMESCALE_PASSWORD_VAR");
            Some("timescale-password".to_owned())
        })
        .unwrap();
        assert_eq!(timescale.provider, Provider::TimescaleDb);
        assert_eq!(timescale.url, "postgresql://user@localhost/metrics");
        assert_eq!(timescale.password.as_deref(), Some("timescale-password"));
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn rejects_unknown_fields_and_legacy_token_fields_in_connections() {
        let legacy_token = toml::from_str::<super::ConfigFile>(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken = 'secret'",
        );
        assert!(legacy_token.is_err());
        let legacy_top_level = toml::from_str::<super::ConfigFile>(
            "influx_url = 'http://localhost'\ninflux_db = 'metrics'\ninflux_token = 'secret'",
        );
        assert!(
            legacy_top_level.is_err(),
            "legacy top-level influx_* keys are rejected"
        );
        let unknown_field = toml::from_str::<super::ConfigFile>(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = 'MY_TOKEN_VAR'\npassword = 'secret'",
        );
        assert!(unknown_field.is_err());
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn database_source_rejects_unknown_connections_and_invalid_filters() {
        // SAFETY: this variable name is unique to this test, so parallel tests cannot race on it.
        unsafe { std::env::set_var("TIMESTRAL_TEST_INFLUX_TOKEN_REJECT", "test-token") };
        let config = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = 'TIMESTRAL_TEST_INFLUX_TOKEN_REJECT'",
        )
        .unwrap();
        assert!(matches!(
            super::DatabaseSource::new(
                &config,
                "other",
                "sensors",
                "time",
                &["value".into()],
                vec![],
                None
            ),
            Err(DatabaseError::UnknownConnection(name)) if name == "other"
        ));
        assert!(matches!(
            super::DatabaseSource::new(
                &config,
                "influx",
                "sensors",
                "time",
                &["value".into()],
                vec![("bad.".into(), super::FilterValue::Text("x".into()))],
                None
            ),
            Err(DatabaseError::InvalidIdentifier(_))
        ));
    }

    #[test]
    fn redacts_url_passwords_in_all_url_shapes() {
        assert_eq!(
            super::redact_url_password("postgresql://user:secret@host:5432/db"),
            "postgresql://user:<redacted>@host:5432/db"
        );
        // Password without user.
        assert_eq!(
            super::redact_url_password("postgres://:secret@host/db"),
            "postgres://:<redacted>@host/db"
        );
        // `@` inside the password: the userinfo ends at the FIRST `@` (like
        // postgres::Config), so `p@ss` is fully masked.
        assert_eq!(
            super::redact_url_password("postgres://user:p@ss@host/db"),
            "postgres://user:<redacted>@ss@host/db"
        );
        // `?` inside the password (before the first `@`) is part of the
        // userinfo, not the query.
        assert_eq!(
            super::redact_url_password("postgres://u:p?ss@h/db"),
            "postgres://u:<redacted>@h/db"
        );
        // Percent-encoded `:` in the userinfo still means a password.
        assert_eq!(
            super::redact_url_password("postgres://user%3Asecret@host/db"),
            "postgres://user%3Asecret:<redacted>@host/db"
        );
        // Password as URL query parameter, also mixed with other params.
        assert_eq!(
            super::redact_url_password("postgresql://host/db?password=secret"),
            "postgresql://host/db?password=<redacted>"
        );
        assert_eq!(
            super::redact_url_password("postgresql://host/db?sslmode=require&Password=s3cret"),
            "postgresql://host/db?sslmode=require&Password=<redacted>"
        );
        // Percent-encoded query key (`%70` = `p`) is decoded before matching.
        assert_eq!(
            super::redact_url_password("postgresql://host/db?%70assword=secret"),
            "postgresql://host/db?%70assword=<redacted>"
        );
        assert_eq!(
            super::redact_url_password("postgresql://host/db?pass%77ord=secret"),
            "postgresql://host/db?pass%77ord=<redacted>"
        );
        assert_eq!(
            super::redact_url_password("postgresql://user:secret@host/db?password=other"),
            "postgresql://user:<redacted>@host/db?password=<redacted>"
        );
        // No password: unchanged.
        assert_eq!(
            super::redact_url_password("postgresql://user@host/db"),
            "postgresql://user@host/db"
        );
        assert_eq!(
            super::redact_url_password("postgresql://host/db?sslmode=require"),
            "postgresql://host/db?sslmode=require"
        );
        // Query params that merely contain "password" are not redacted.
        assert_eq!(
            super::redact_url_password("postgresql://host/db?passfile=/run/secrets/pg&xpassword=1"),
            "postgresql://host/db?passfile=/run/secrets/pg&xpassword=1"
        );
        // Strings without a scheme (rejected as connection URLs, but still
        // masked in debug output): everything from the first `password`
        // token onward is redacted, including quoted values.
        assert_eq!(
            super::redact_url_password("localhost:5432"),
            "localhost:5432"
        );
        assert_eq!(
            super::redact_url_password("host=h password=secret dbname=m"),
            "host=h password=<redacted>"
        );
        assert_eq!(
            super::redact_url_password("host=h password = 'my secret'"),
            "host=h password=<redacted>"
        );
        // Nothing redacted leaks the secret.
        for url in [
            "postgresql://user:secret@host/db",
            "postgres://:secret@host/db",
            "postgres://user:p@ss@host/db",
            "postgres://u:p?ss@h/db",
            "postgresql://host/db?password=secret",
            "postgresql://host/db?sslmode=require&password=s3cret",
            "postgresql://host/db?%70assword=secret",
            "postgresql://host/db?pass%77ord=s3cret",
            "host=h password=secret dbname=m",
            "host=h password='my secret'",
        ] {
            let redacted = super::redact_url_password(url);
            assert!(!redacted.contains("secret"), "leak in: {redacted}");
            assert!(!redacted.contains("p@ss"), "leak in: {redacted}");
            assert!(!redacted.contains("p?ss"), "leak in: {redacted}");
            assert!(!redacted.contains("s3cret"), "leak in: {redacted}");
        }
    }

    #[test]
    #[cfg(feature = "postgres")]
    fn detects_embedded_passwords_regardless_of_url_parseability() {
        for url in [
            "postgresql://user:secret@host/db",
            "postgres://:secret@host/db",
            "postgres://user:p@ss@host/db",
            // `?` inside the password before the first `@`.
            "postgres://u:p?ss@h/db",
            // Percent-encoded `:` in the userinfo.
            "postgres://user%3Asecret@host/db",
            "postgresql://host/db?password=secret",
            "postgresql://host:5432/db?sslmode=require&password=s3cret",
            "postgresql://host/db?PASSWORD=x",
            // Percent-encoded query keys decode to `password`.
            "postgresql://host/db?%70assword=secret",
            "postgresql://host/db?pass%77ord=secret",
            "postgresql://host/db?%70ass%77ord=x",
            // Malformed URLs must still be rejected, not waved through.
            "postgresql://user:secret@host/db trailing-garbage",
            "postgresql://host/db?password=secret trailing-garbage",
        ] {
            assert!(super::url_embeds_password(url), "not detected: {url}");
        }
        for url in [
            "postgresql://user@host:5432/db",
            "postgresql://host/db",
            "postgresql://host/db?sslmode=require",
            "postgresql://host/db?passfile=/run/secrets/pg",
            "postgresql://host/db?xpassword=1",
            "postgresql://host/db?pass%20word=1",
            "host=localhost password=secret",
            "not-a-postgres-url",
        ] {
            assert!(!super::url_embeds_password(url), "false positive: {url}");
        }
    }

    #[test]
    #[cfg(feature = "influx3")]
    fn rejects_influx_connection_with_non_http_url_or_embedded_password() {
        // Only http(s) URLs are accepted for InfluxDB 3.
        for url in [
            "localhost:8181",
            "host=localhost password=secret",
            "postgres://user@host/db",
        ] {
            let config: super::ConfigFile = toml::from_str(&format!(
                "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = '{url}'\ndatabase = 'metrics'\ntoken_env = 'MY_TOKEN_VAR'"
            ))
            .unwrap();
            assert!(
                matches!(
                    super::resolve_connection_with_env(&config, "influx", &mut |_| {
                        Some("token".to_owned())
                    }),
                    Err(DatabaseError::InvalidConnectionUrl { connection, .. }) if connection == "influx"
                ),
                "expected InvalidConnectionUrl for {url}"
            );
            assert!(!format!("{config:?}").contains("secret"));
        }
        // A password in the userinfo of an http URL is rejected, too.
        let config: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://user:secret@host:8181'\ndatabase = 'metrics'\ntoken_env = 'MY_TOKEN_VAR'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&config, "influx", &mut |_| {
                Some("token".to_owned())
            }),
            Err(DatabaseError::PasswordInUrl { connection, field: "token_env", .. })
                if connection == "influx"
        ));
        assert!(!format!("{config:?}").contains("secret"));
    }

    #[test]
    fn parse_config_error_does_not_echo_config_contents() {
        let dir = std::env::temp_dir().join(format!(
            "timestral-parse-config-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "[[connections]]\nname = 'x'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ntoken = 'cleartext-secret-token'\n",
        )
        .unwrap();
        let error = super::load_config(&path).unwrap_err();
        assert!(matches!(error, DatabaseError::ParseConfig(_)));
        let message = format!("{error}");
        let chain = format!("{error:?}");
        assert!(!message.contains("cleartext-secret-token"));
        assert!(!chain.contains("cleartext-secret-token"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[cfg(all(feature = "influx3", feature = "postgres"))]
    fn rejects_credential_fields_of_the_other_provider() {
        let influx_with_password_env: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'influx'\nprovider = 'influxdb3'\nurl = 'http://localhost'\ndatabase = 'metrics'\ntoken_env = 'T'\npassword_env = 'P'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&influx_with_password_env, "influx", &mut |_| {
                Some("x".to_owned())
            }),
            Err(DatabaseError::WrongProviderCredentialField {
                field: "password_env",
                provider: "influxdb3",
                ..
            })
        ));
        let timescale_with_token_env: super::ConfigFile = toml::from_str(
            "[[connections]]\nname = 'timescale'\nprovider = 'timescaledb'\nurl = 'postgresql://user@localhost/metrics'\npassword_env = 'P'\ntoken_env = 'T'",
        )
        .unwrap();
        assert!(matches!(
            super::resolve_connection_with_env(&timescale_with_token_env, "timescale", &mut |_| {
                Some("x".to_owned())
            }),
            Err(DatabaseError::WrongProviderCredentialField {
                field: "token_env",
                provider: "timescaledb",
                ..
            })
        ));
    }
}
