//! OpenFOAM `system/controlDict` `functions` injection (`solverInfo` residuals & `forces` probes)
//! and incremental background tailer for `postProcessing/residuals/0/solverInfo.dat`.

use std::collections::BTreeMap;

use fieldcraft_solver_api::telemetry::{LogStream, TelemetryEvent, now_unix_ms};

use crate::dict_ast::FoamValue;

/// Build the `functions` sub-dictionary injected into `system/controlDict`.
pub fn build_function_objects(
    residual_fields: &[&str],
    force_patches: &[String],
    rho_inf: f64,
    center_of_rotation: [f64; 3],
) -> FoamValue {
    let mut funcs: Vec<(String, FoamValue)> = Vec::new();

    // Built-in ESI OpenFOAM `solverInfo` function object writes `postProcessing/residuals/0/solverInfo.dat`.
    let fields_list: Vec<FoamValue> = residual_fields
        .iter()
        .map(|&f| FoamValue::word(f))
        .collect();
    funcs.push((
        "residuals".to_string(),
        FoamValue::dict(vec![
            ("type", FoamValue::word("solverInfo")),
            ("libs", FoamValue::List(vec![FoamValue::word("utilityFunctionObjects")])),
            ("fields", FoamValue::List(fields_list)),
            ("writeResidualFields", FoamValue::word("no")),
            ("writeControl", FoamValue::word("timeStep")),
            ("writeInterval", FoamValue::Int(1)),
        ]),
    ));

    // Optional `forces` probe on named wall patches.
    if !force_patches.is_empty() {
        let patches: Vec<FoamValue> = force_patches.iter().map(FoamValue::word).collect();
        funcs.push((
            "forces".to_string(),
            FoamValue::dict(vec![
                ("type", FoamValue::word("forces")),
                ("libs", FoamValue::List(vec![FoamValue::word("forces")])),
                ("patches", FoamValue::List(patches)),
                ("rho", FoamValue::word("rhoInf")),
                ("rhoInf", FoamValue::Scalar(rho_inf)),
                ("CofR", FoamValue::Vector(center_of_rotation)),
                ("writeControl", FoamValue::word("timeStep")),
                ("writeInterval", FoamValue::Int(1)),
            ]),
        ));
    }

    FoamValue::Dict(funcs)
}

/// Parse an OpenFOAM stdout solver line such as:
/// `smoothSolver:  Solving for Ux, Initial residual = 0.0123, Final residual = 0.00045, No Iterations 3`
pub fn parse_stdout_residual_line(line: &str, _stream: LogStream) -> Vec<TelemetryEvent> {
    let trimmed = line.trim();
    if let Some(after_solving) = trimmed.split("Solving for ").nth(1) {
        let field = after_solving
            .split(',')
            .next()
            .map(str::trim)
            .unwrap_or("");
        if field.is_empty() {
            return Vec::new();
        }
        let initial = extract_number_after(after_solving, "Initial residual =").unwrap_or(0.0);
        let final_res = extract_number_after(after_solving, "Final residual =").unwrap_or(initial);
        return vec![TelemetryEvent::Residual {
            iteration: 0,
            time: 0.0,
            field: field.to_string(),
            initial,
            final_residual: final_res,
            timestamp_unix_ms: now_unix_ms(),
        }];
    }
    Vec::new()
}

fn extract_number_after(s: &str, marker: &str) -> Option<f64> {
    let rest = s.split(marker).nth(1)?.trim_start();
    let tok = rest.split([',', ' ', '\t']).next()?;
    tok.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse a `postProcessing/residuals/0/solverInfo.dat` file (or newly appended lines) into
/// structured `TelemetryEvent::Residual` packets.
pub fn parse_solver_info_dat(content: &str) -> Vec<TelemetryEvent> {
    let mut headers: Vec<String> = Vec::new();
    let mut events = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('#') {
            let cols: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
            if cols.first().is_some_and(|c| c == "Time") {
                headers = cols;
            }
            continue;
        }
        if headers.is_empty() {
            continue;
        }
        let vals: Vec<&str> = trimmed.split_whitespace().collect();
        let Some(time) = vals.first().and_then(|v| v.parse::<f64>().ok()) else {
            continue;
        };
        let iter = time.round().max(0.0) as u64;

        // Collect `<field>_initial` and `<field>_final` pairs from columns.
        let mut field_init: BTreeMap<String, f64> = BTreeMap::new();
        let mut field_final: BTreeMap<String, f64> = BTreeMap::new();
        for (col_name, val_str) in headers.iter().zip(vals.iter()) {
            if let Some(f) = col_name.strip_suffix("_initial")
                && let Ok(v) = val_str.parse::<f64>()
                && v.is_finite()
            {
                field_init.insert(f.to_string(), v);
            } else if let Some(f) = col_name.strip_suffix("_final")
                && let Ok(v) = val_str.parse::<f64>()
                && v.is_finite()
            {
                field_final.insert(f.to_string(), v);
            }
        }
        for (field, init) in field_init {
            let fin = field_final.get(&field).copied().unwrap_or(init);
            events.push(TelemetryEvent::Residual {
                iteration: iter,
                time,
                field,
                initial: init,
                final_residual: fin,
                timestamp_unix_ms: now_unix_ms(),
            });
        }
    }

    events
}

/// Background file-tailer thread that watches `postProcessing/residuals/0/solverInfo.dat`
/// incrementally and emits `TelemetryEvent::Residual` packets to the UI chart channel.
#[cfg(not(target_arch = "wasm32"))]
pub mod tailer {
    use std::fs::File;
    use std::io::{BufRead, BufReader, Seek, SeekFrom};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use crossbeam_channel::Sender;
    use fieldcraft_solver_api::telemetry::TelemetryEvent;

    use super::parse_solver_info_dat;

    /// Handle to a running incremental residual file-tailer thread.
    pub struct ResidualTailer {
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl ResidualTailer {
        /// Spawn a background tailer reading `<case_dir>/postProcessing/residuals/0/solverInfo.dat`.
        pub fn spawn(case_dir: PathBuf, tx: Sender<TelemetryEvent>) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_flag = Arc::clone(&stop);
            let target = case_dir
                .join("postProcessing")
                .join("residuals")
                .join("0")
                .join("solverInfo.dat");

            let handle = std::thread::spawn(move || {
                let mut offset: u64 = 0;
                let mut header_line = String::new();
                while !stop_flag.load(Ordering::Relaxed) {
                    if let Ok(mut file) = File::open(&target)
                        && let Ok(meta) = file.metadata()
                        && meta.len() > offset
                        && file.seek(SeekFrom::Start(offset)).is_ok()
                    {
                        let mut reader = BufReader::new(file);
                        let mut chunk = String::new();
                        let mut line = String::new();
                        while let Ok(n) = reader.read_line(&mut line) {
                            if n == 0 {
                                break;
                            }
                            offset += n as u64;
                            if line.trim_start().starts_with("# Time") {
                                header_line = line.clone();
                            }
                            chunk.push_str(&line);
                            line.clear();
                        }
                        let combined = if !header_line.is_empty() && !chunk.contains("# Time") {
                            format!("{header_line}{chunk}")
                        } else {
                            chunk
                        };
                        for ev in parse_solver_info_dat(&combined) {
                            let _ = tx.try_send(ev);
                        }
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            });

            Self {
                stop,
                handle: Some(handle),
            }
        }

        /// Stop the background tailer cleanly and join its thread.
        pub fn stop(mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}
