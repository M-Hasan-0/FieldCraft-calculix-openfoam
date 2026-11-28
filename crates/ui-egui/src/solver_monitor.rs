//! External solver job monitor and live log-scale residual convergence chart panel.
//!
//! Consumes [`TelemetryEvent`] packets from the lock-free `crossbeam-channel` without blocking
//! the egui render loop, displays per-field convergence curves (`Ux`, `Uy`, `p`, `h`, `force`),
//! case directory provenance, raw log tail, and a graceful Cancel button (`AtomicBool`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crossbeam_channel::Receiver;
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use fieldcraft_solver_api::telemetry::{LogStream, TelemetryEvent};

/// Maximum residual points retained per field in the live chart.
const MAX_RESIDUAL_POINTS: usize = 2000;

/// Maximum raw solver stdout/stderr lines retained in the monitor scrollback.
const MAX_LOG_LINES: usize = 256;

/// Palette of distinct curve colors for residual fields (`Ux`, `Uy`, `Uz`, `p`, `k`, `omega`, `h`).
const FIELD_COLORS: [Color32; 7] = [
    Color32::from_rgb(66, 165, 245),  // blue
    Color32::from_rgb(239, 83, 80),   // red
    Color32::from_rgb(102, 187, 106), // green
    Color32::from_rgb(255, 167, 38),  // orange
    Color32::from_rgb(171, 71, 188),  // purple
    Color32::from_rgb(38, 198, 218),  // cyan
    Color32::from_rgb(255, 202, 40),  // amber
];

/// Current lifecycle status of an external solver run.
#[derive(Debug, Clone, PartialEq)]
pub enum JobStatus {
    Idle,
    Running { solver: String, case_dir: String },
    Completed { solver: String, exit_code: i32, elapsed_secs: f64, cancelled: bool },
}

/// Live UI state for monitoring an external CalculiX or OpenFOAM subprocess job.
pub struct SolverMonitorState {
    pub status: JobStatus,
    /// Per-field `(sample_index, log10(final_residual))` history.
    pub residual_series: BTreeMap<String, VecDeque<(f64, f64)>>,
    /// Latest raw residual value per field.
    pub latest_residuals: BTreeMap<String, f64>,
    /// Recent stdout/stderr lines from the running solver.
    pub log_tail: VecDeque<(LogStream, String)>,
    rx: Option<Receiver<TelemetryEvent>>,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for SolverMonitorState {
    fn default() -> Self {
        Self::new()
    }
}

impl SolverMonitorState {
    pub fn new() -> Self {
        Self {
            status: JobStatus::Idle,
            residual_series: BTreeMap::new(),
            latest_residuals: BTreeMap::new(),
            log_tail: VecDeque::with_capacity(MAX_LOG_LINES),
            rx: None,
            cancel_flag: None,
        }
    }

    /// Attach a live telemetry receiver and cancellation handle for a newly started job.
    pub fn attach_job(&mut self, rx: Receiver<TelemetryEvent>, cancel_flag: Arc<AtomicBool>) {
        self.residual_series.clear();
        self.latest_residuals.clear();
        self.log_tail.clear();
        self.rx = Some(rx);
        self.cancel_flag = Some(cancel_flag);
    }

    /// Trigger graceful cancellation of the active external solver subprocess.
    pub fn request_cancel(&self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
    }

    /// Drain pending telemetry packets non-blockingly (safe to call every egui frame).
    /// Returns the number of events processed.
    pub fn poll(&mut self) -> usize {
        let mut batch = Vec::new();
        if let Some(rx) = &self.rx {
            // Bound per-frame drain to keep the UI responsive under heavy log bursts.
            for _ in 0..512 {
                match rx.try_recv() {
                    Ok(ev) => batch.push(ev),
                    Err(_) => break,
                }
            }
        }
        let count = batch.len();
        for ev in batch {
            self.ingest(ev);
        }
        count
    }

    /// Process a single [`TelemetryEvent`] into chart series and log scrollback.
    pub fn ingest(&mut self, event: TelemetryEvent) {
        match event {
            TelemetryEvent::Started { solver, case_dir, .. } => {
                self.status = JobStatus::Running { solver, case_dir };
            }
            TelemetryEvent::Residual { field, final_residual, .. } => {
                if final_residual.is_finite() {
                    self.latest_residuals.insert(field.clone(), final_residual);
                    let entry = self.residual_series.entry(field).or_insert_with(|| VecDeque::with_capacity(256));
                    let x = (entry.len() + 1) as f64;
                    let y_log = final_residual.max(1e-16).log10();
                    if entry.len() >= MAX_RESIDUAL_POINTS {
                        let _ = entry.pop_front();
                    }
                    entry.push_back((x, y_log));
                }
            }
            TelemetryEvent::LogLine { stream, line, .. } => {
                if self.log_tail.len() >= MAX_LOG_LINES {
                    let _ = self.log_tail.pop_front();
                }
                self.log_tail.push_back((stream, line));
            }
            TelemetryEvent::Completed { exit_code, elapsed_secs, cancelled, .. } => {
                let solver = match &self.status {
                    JobStatus::Running { solver, .. } => solver.clone(),
                    JobStatus::Completed { solver, .. } => solver.clone(),
                    JobStatus::Idle => "External Solver".to_string(),
                };
                self.status = JobStatus::Completed { solver, exit_code, elapsed_secs, cancelled };
            }
            TelemetryEvent::Probe { .. } | TelemetryEvent::Progress { .. } => {}
        }
    }

    /// Draw the Job Monitor & Live Convergence Chart inside an egui panel.
    pub fn ui(&mut self, ui: &mut Ui) {
        self.poll();

        ui.horizontal(|ui| {
            ui.heading("External Solver Monitor");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if matches!(self.status, JobStatus::Running { .. }) && ui.button("Cancel Run").clicked() {
                    self.request_cancel();
                }
            });
        });
        ui.separator();

        match &self.status {
            JobStatus::Idle => {
                ui.label("No active external solver job.");
            }
            JobStatus::Running { solver, case_dir } => {
                ui.label(RichText::new(format!("Running: {solver}")).strong());
                ui.small(format!("Case directory: {case_dir}"));
            }
            JobStatus::Completed { solver, exit_code, elapsed_secs, cancelled } => {
                let state = if *cancelled {
                    "Cancelled"
                } else if *exit_code == 0 {
                    "Converged / Completed"
                } else {
                    "Failed"
                };
                ui.label(RichText::new(format!("{solver}: {state} (exit {exit_code}, {elapsed_secs:.2}s)")).strong());
            }
        }

        if !self.residual_series.is_empty() {
            ui.add_space(6.0);
            ui.label(RichText::new("Residual Convergence (log10)").strong());
            draw_convergence_chart(ui, &self.residual_series);

            ui.horizontal_wrapped(|ui| {
                for (idx, (field, &val)) in self.latest_residuals.iter().enumerate() {
                    let color = FIELD_COLORS[idx % FIELD_COLORS.len()];
                    ui.colored_label(color, format!("{field}: {val:.2e}"));
                }
            });
        }

        if !self.log_tail.is_empty() {
            ui.add_space(6.0);
            ui.collapsing("Solver Output Log", |ui| {
                egui::ScrollArea::vertical().max_height(180.0).stick_to_bottom(true).show(ui, |ui| {
                    for (stream, line) in &self.log_tail {
                        let color = match stream {
                            LogStream::Stdout => ui.visuals().text_color(),
                            LogStream::Stderr => Color32::from_rgb(239, 83, 80),
                        };
                        ui.label(RichText::new(line).monospace().size(11.0).color(color));
                    }
                });
            });
        }
    }
}

fn draw_convergence_chart(ui: &mut Ui, series: &BTreeMap<String, VecDeque<(f64, f64)>>) {
    let desired = Vec2::new(ui.available_width().max(220.0), 150.0);
    let (rect, _resp) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 4.0, Color32::from_gray(24));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, Color32::from_gray(70)), egui::StrokeKind::Inside);

    let plot_rect = Rect::from_min_max(Pos2::new(rect.min.x + 8.0, rect.min.y + 8.0), Pos2::new(rect.max.x - 8.0, rect.max.y - 8.0));

    let mut x_max = 1.0_f64;
    let mut y_min = -6.0_f64;
    let mut y_max = 0.0_f64;
    for pts in series.values() {
        for &(x, y) in pts {
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    let y_span = (y_max - y_min).max(1.0);

    // Horizontal log-decade gridlines
    let grid_stroke = Stroke::new(0.5, Color32::from_gray(50));
    let min_dec = y_min.floor() as i32;
    let max_dec = y_max.ceil() as i32;
    for dec in min_dec..=max_dec {
        let frac = ((dec as f64) - y_min) / y_span;
        if (0.0..=1.0).contains(&frac) {
            let py = plot_rect.max.y - (frac as f32) * plot_rect.height();
            painter.line_segment([Pos2::new(plot_rect.min.x, py), Pos2::new(plot_rect.max.x, py)], grid_stroke);
        }
    }

    // Draw each field's convergence curve
    for (idx, pts) in series.values().enumerate() {
        let color = FIELD_COLORS[idx % FIELD_COLORS.len()];
        let stroke = Stroke::new(1.5, color);
        let screen_pts: Vec<Pos2> = pts
            .iter()
            .map(|&(x, y)| {
                let fx = ((x - 1.0) / (x_max - 1.0).max(1.0)) as f32;
                let fy = ((y - y_min) / y_span) as f32;
                Pos2::new(plot_rect.min.x + fx * plot_rect.width(), plot_rect.max.y - fy * plot_rect.height())
            })
            .collect();
        if screen_pts.len() >= 2 {
            painter.add(egui::Shape::line(screen_pts, stroke));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use fieldcraft_solver_api::TelemetryChannel;

    #[test]
    fn solver_monitor_ingests_telemetry_and_triggers_cancel() {
        let (tx, rx) = TelemetryChannel::unbounded().split();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut monitor = SolverMonitorState::new();
        monitor.attach_job(rx, Arc::clone(&cancel));

        tx.send(TelemetryEvent::Started { solver: "OpenFOAM v2412".to_string(), case_dir: "/tmp/case".to_string(), timestamp_unix_ms: 1 }).unwrap();
        tx.send(TelemetryEvent::Residual {
            iteration: 1,
            time: 1.0,
            field: "Ux".to_string(),
            initial: 0.5,
            final_residual: 1e-6,
            timestamp_unix_ms: 2,
        })
        .unwrap();

        assert_eq!(monitor.poll(), 2);
        assert!(matches!(monitor.status, JobStatus::Running { .. }));
        assert_eq!(monitor.latest_residuals.get("Ux").copied(), Some(1e-6));
        assert_eq!(monitor.residual_series["Ux"].len(), 1);

        monitor.request_cancel();
        assert!(cancel.load(Ordering::Relaxed));
    }
}
