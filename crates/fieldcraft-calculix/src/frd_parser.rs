//! Zero-copy streaming CalculiX `.frd` result parser supporting ASCII (format 1) and
//! IEEE-754 little-endian 32-bit/64-bit binary (format 2 / 3) `100C` nodal result blocks.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use fieldcraft_solver_api::{FieldDataset, SolverError};

use crate::invariants::{principal_stresses_parallel, von_mises_parallel};

/// Raw parsed `.frd` dataset before or alongside FieldCraft dataset conversion.
#[derive(Debug, Clone)]
pub struct FrdData {
    pub project: String,
    pub time: f64,
    pub nodes: BTreeMap<u32, [f64; 3]>,
    pub nodal_blocks: Vec<FrdResultBlock>,
}

/// One `100C` nodal result block from a `.frd` file (e.g., `DISP`, `STRESS`, `TOSTRAIN`, `NDTEMP`).
#[derive(Debug, Clone)]
pub struct FrdResultBlock {
    pub name: String,
    pub time: f64,
    pub format_flag: u8,
    pub components: Vec<String>,
    /// Values keyed by 1-based CalculiX node ID.
    pub values: BTreeMap<u32, Vec<f64>>,
}

/// Parse a `.frd` file on disk into a unified [`FieldDataset`] with parallel Von Mises &
/// principal stress invariants computed automatically whenever a `STRESS` block is present.
pub fn parse_frd_file(path: &Path) -> Result<FieldDataset, SolverError> {
    let file_str = path.display().to_string();
    let file = File::open(path).map_err(|e| SolverError::io(&file_str, e))?;
    let mut reader = BufReader::new(file);
    let frd = parse_frd_stream(&mut reader, &file_str)?;
    Ok(frd_to_field_dataset(&frd))
}

/// Parse a `.frd` stream from any [`BufRead`] source (ASCII `format=1` and binary `format=2/3`).
pub fn parse_frd_stream<R: BufRead>(reader: &mut R, file_name: &str) -> Result<FrdData, SolverError> {
    let mut project = String::new();
    let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut nodal_blocks: Vec<FrdResultBlock> = Vec::new();
    let mut latest_time = 0.0_f64;

    let mut line_buf = Vec::<u8>::new();
    let mut line_no: usize = 0;

    loop {
        line_buf.clear();
        let n = reader
            .read_until(b'\n', &mut line_buf)
            .map_err(|e| SolverError::io(file_name, e))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let line = trim_crlf(&line_buf);
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();

        if trimmed.starts_with("9999") {
            break;
        }

        if let Some(rest) = text.strip_prefix("    1C") {
            project = rest.trim().to_string();
            continue;
        }

        // 2C node block header: columns 25..36 = node count, column 74 (0-based 73) = format flag (1 ASCII, 2/3 binary).
        if text.starts_with("    2C") {
            let count = parse_header_count(&text, file_name, line_no)?;
            let fmt_flag = parse_format_flag(&text);
            parse_node_block(reader, file_name, &mut line_no, count, fmt_flag, &mut nodes)?;
            continue;
        }

        // 3C element block header: skip cleanly in both ASCII and binary forms.
        if text.starts_with("    3C") {
            let count = parse_header_count(&text, file_name, line_no)?;
            let fmt_flag = parse_format_flag(&text);
            skip_element_block(reader, file_name, &mut line_no, count, fmt_flag)?;
            continue;
        }

        // 100C nodal result block header:
        // col 13..24 = time value, col 25..36 = num nodes, col 74 (0-based 73) = format (1 ASCII, 2 f32 binary, 3 f64 binary).
        if text.starts_with("  100C") || trimmed.starts_with("100C") {
            let count = parse_header_count(&text, file_name, line_no)?;
            let time = parse_header_time(&text);
            let fmt_flag = parse_format_flag(&text);
            latest_time = time;
            let block = parse_result_block(reader, file_name, &mut line_no, count, time, fmt_flag)?;
            nodal_blocks.push(block);
            continue;
        }
    }

    Ok(FrdData {
        project,
        time: latest_time,
        nodes,
        nodal_blocks,
    })
}

fn trim_crlf(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    &bytes[..end]
}

/// Extract the format flag at 1-based column 74 (0-based index 73), falling back to the last digit on the line.
fn parse_format_flag(line: &str) -> u8 {
    let bytes = line.as_bytes();
    if bytes.len() >= 74
        && bytes[73].is_ascii_digit()
    {
        return bytes[73] - b'0';
    }
    line.trim()
        .rsplit_once(char::is_whitespace)
        .and_then(|(_, last)| last.parse::<u8>().ok())
        .unwrap_or(1)
}

/// Extract integer entity count from columns 25..36 (0-based 24..36) of `2C` / `3C` / `100C` headers.
fn parse_header_count(line: &str, file_name: &str, line_no: usize) -> Result<usize, SolverError> {
    if line.len() >= 36 {
        let slice = line[24..36].trim();
        if let Ok(n) = slice.parse::<usize>() {
            return Ok(n);
        }
    }
    // Fallback token scan for shortened test headers.
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() >= 3
        && let Ok(n) = tokens[2].parse::<usize>()
    {
        return Ok(n);
    }
    if tokens.len() >= 2
        && let Ok(n) = tokens[1].parse::<usize>()
    {
        return Ok(n);
    }
    Err(SolverError::ResultParse {
        file: file_name.to_string(),
        line: line_no,
        message: format!("unable to parse record count from header: '{line}'"),
    })
}

fn parse_header_time(line: &str) -> f64 {
    if line.len() >= 24 {
        let slice = line[12..24].trim();
        if let Ok(t) = slice.parse::<f64>()
            && t.is_finite()
        {
            return t;
        }
    }
    0.0
}

fn parse_node_block<R: BufRead>(
    reader: &mut R,
    file_name: &str,
    line_no: &mut usize,
    count: usize,
    fmt_flag: u8,
    nodes: &mut BTreeMap<u32, [f64; 3]>,
) -> Result<(), SolverError> {
    match fmt_flag {
        1 => {
            let mut buf = Vec::new();
            loop {
                buf.clear();
                let n = reader.read_until(b'\n', &mut buf).map_err(|e| SolverError::io(file_name, e))?;
                if n == 0 {
                    break;
                }
                *line_no += 1;
                let s = String::from_utf8_lossy(trim_crlf(&buf));
                if s.starts_with(" -3") {
                    break;
                }
                if s.starts_with(" -1") {
                    let (nid, coords) = parse_ascii_node_line(&s, file_name, *line_no)?;
                    nodes.insert(nid, coords);
                }
            }
        }
        2 => {
            // Binary 32-bit float: i32 node_id + 3 * f32 (16 bytes/node)
            let mut rec = [0u8; 16];
            for _ in 0..count {
                reader.read_exact(&mut rec).map_err(|e| SolverError::io(file_name, e))?;
                let nid = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                let x = f32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]) as f64;
                let y = f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]) as f64;
                let z = f32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]) as f64;
                if let Ok(u) = u32::try_from(nid) {
                    nodes.insert(u, [x, y, z]);
                }
            }
        }
        3 => {
            // Binary 64-bit float: i32 node_id + 3 * f64 (28 bytes/node)
            let mut rec = [0u8; 28];
            for _ in 0..count {
                reader.read_exact(&mut rec).map_err(|e| SolverError::io(file_name, e))?;
                let nid = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                let x = f64::from_le_bytes([rec[4], rec[5], rec[6], rec[7], rec[8], rec[9], rec[10], rec[11]]);
                let y = f64::from_le_bytes([rec[12], rec[13], rec[14], rec[15], rec[16], rec[17], rec[18], rec[19]]);
                let z = f64::from_le_bytes([rec[20], rec[21], rec[22], rec[23], rec[24], rec[25], rec[26], rec[27]]);
                if let Ok(u) = u32::try_from(nid) {
                    nodes.insert(u, [x, y, z]);
                }
            }
        }
        other => {
            return Err(SolverError::ResultParse {
                file: file_name.to_string(),
                line: *line_no,
                message: format!("unsupported 2C node block format flag {other}"),
            });
        }
    }
    Ok(())
}

fn parse_ascii_node_line(s: &str, file_name: &str, line_no: usize) -> Result<(u32, [f64; 3]), SolverError> {
    if s.len() >= 49 {
        let id_str = s[3..13].trim();
        let x_str = s[13..25].trim();
        let y_str = s[25..37].trim();
        let z_str = s[37..49].trim();
        if let (Ok(id), Ok(x), Ok(y), Ok(z)) = (
            id_str.parse::<u32>(),
            x_str.parse::<f64>(),
            y_str.parse::<f64>(),
            z_str.parse::<f64>(),
        ) {
            return Ok((id, [x, y, z]));
        }
    }
    // Fallback whitespace tokenization for short lines.
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() >= 5
        && let (Ok(id), Ok(x), Ok(y), Ok(z)) = (
            parts[1].parse::<u32>(),
            parts[2].parse::<f64>(),
            parts[3].parse::<f64>(),
            parts[4].parse::<f64>(),
        )
    {
        return Ok((id, [x, y, z]));
    }
    Err(SolverError::ResultParse {
        file: file_name.to_string(),
        line: line_no,
        message: format!("malformed 2C ASCII node line: '{s}'"),
    })
}

fn skip_element_block<R: BufRead>(
    reader: &mut R,
    file_name: &str,
    line_no: &mut usize,
    count: usize,
    fmt_flag: u8,
) -> Result<(), SolverError> {
    if fmt_flag == 1 {
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf).map_err(|e| SolverError::io(file_name, e))?;
            if n == 0 {
                break;
            }
            *line_no += 1;
            if buf.starts_with(b" -3") {
                break;
            }
        }
    } else {
        // Binary 3C records: 4 x i32 header (elem_id, type, group, mat) + N_nodes(type) x i32.
        let mut hdr = [0u8; 16];
        for _ in 0..count {
            reader.read_exact(&mut hdr).map_err(|e| SolverError::io(file_name, e))?;
            let etype = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let n_nodes = frd_elem_node_count(etype);
            let mut skip_buf = vec![0u8; n_nodes * 4];
            reader.read_exact(&mut skip_buf).map_err(|e| SolverError::io(file_name, e))?;
        }
    }
    Ok(())
}

fn frd_elem_node_count(frd_type: i32) -> usize {
    match frd_type {
        1 => 8,   // he8
        2 => 6,   // pe6
        3 => 4,   // te4
        4 => 20,  // he20
        5 => 15,  // pe15
        6 => 10,  // te10
        7 => 3,   // tr3
        8 => 6,   // tr6
        9 => 4,   // qu4
        10 => 8,  // qu8
        11 => 2,  // be2
        12 => 3,  // be3
        _ => 0,
    }
}

fn parse_result_block<R: BufRead>(
    reader: &mut R,
    file_name: &str,
    line_no: &mut usize,
    node_count: usize,
    time: f64,
    fmt_flag: u8,
) -> Result<FrdResultBlock, SolverError> {
    let mut name = String::new();
    let mut declared_comps: usize = 0;
    let mut components: Vec<String> = Vec::new();
    let mut stored_comps: usize = 0;
    let mut values: BTreeMap<u32, Vec<f64>> = BTreeMap::new();

    // Read -4 and -5 metadata header lines first.
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf).map_err(|e| SolverError::io(file_name, e))?;
        if n == 0 {
            break;
        }
        *line_no += 1;
        let s = String::from_utf8_lossy(trim_crlf(&buf));
        if s.starts_with(" -4") {
            let toks: Vec<&str> = s.split_whitespace().collect();
            if toks.len() >= 3 {
                name = toks[1].to_string();
                declared_comps = toks[2].parse::<usize>().unwrap_or(0);
            }
        } else if s.starts_with(" -5") {
            let toks: Vec<&str> = s.split_whitespace().collect();
            if toks.len() >= 2 {
                // CalculiX -5 records sometimes include computed/derived components (e.g., ALL in DISP)
                // whose 5th column (exist flag) is 1 rather than 0, or whose last column is 1.
                // Standard stored components have exist == 0 (or fewer tokens in simplified fixtures).
                let is_derived_all = toks[1] == "ALL" || toks.get(5).is_some_and(|&f| f == "1");
                if !is_derived_all {
                    components.push(toks[1].to_string());
                    stored_comps += 1;
                }
            }
            if declared_comps > 0 && (components.len() + usize::from(stored_comps < declared_comps && s.contains("ALL"))) >= declared_comps {
                // Keep reading until all declared -5 lines are consumed.
                declared_comps = declared_comps.saturating_sub(1);
                if declared_comps == 0 && (fmt_flag == 2 || fmt_flag == 3) {
                    break;
                }
                continue;
            }
            if declared_comps > 0 {
                declared_comps = declared_comps.saturating_sub(1);
                if declared_comps == 0 && (fmt_flag == 2 || fmt_flag == 3) {
                    break;
                }
            }
        } else if s.starts_with(" -1") {
            // We are in ASCII mode and hit the first nodal value line directly!
            let (nid, row) = parse_ascii_result_line(&s, stored_comps.max(1), file_name, *line_no)?;
            values.insert(nid, row);
            break;
        } else if s.starts_with(" -3") {
            return Ok(FrdResultBlock {
                name,
                time,
                format_flag: fmt_flag,
                components,
                values,
            });
        }
    }

    let ncomp = stored_comps.max(components.len());
    match fmt_flag {
        1 => {
            // Continue reading remaining ASCII `-1` (and `-2` continuation) lines until `-3`.
            let mut last_nid: Option<u32> = values.keys().next_back().copied();
            loop {
                buf.clear();
                let n = reader.read_until(b'\n', &mut buf).map_err(|e| SolverError::io(file_name, e))?;
                if n == 0 {
                    break;
                }
                *line_no += 1;
                let s = String::from_utf8_lossy(trim_crlf(&buf));
                if s.starts_with(" -3") {
                    break;
                }
                if s.starts_with(" -1") {
                    let (nid, row) = parse_ascii_result_line(&s, ncomp, file_name, *line_no)?;
                    last_nid = Some(nid);
                    values.insert(nid, row);
                } else if s.starts_with(" -2")
                    && let Some(nid) = last_nid
                    && let Some(entry) = values.get_mut(&nid)
                {
                    let extra = parse_fixed_width_floats(&s[13.min(s.len())..], file_name, *line_no)?;
                    entry.extend(extra);
                }
            }
        }
        2 => {
            // Binary 32-bit IEEE-754 little-endian: i32 node_id + ncomp * f32
            let mut id_buf = [0u8; 4];
            let mut comp_buf = vec![0u8; ncomp * 4];
            for _ in 0..node_count {
                reader.read_exact(&mut id_buf).map_err(|e| SolverError::io(file_name, e))?;
                reader.read_exact(&mut comp_buf).map_err(|e| SolverError::io(file_name, e))?;
                let nid = i32::from_le_bytes(id_buf);
                let mut row = Vec::with_capacity(ncomp);
                for &chunk in comp_buf.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(chunk) as f64;
                    row.push(v);
                }
                if let Ok(u) = u32::try_from(nid) {
                    values.insert(u, row);
                }
            }
        }
        3 => {
            // Binary 64-bit IEEE-754 little-endian: i32 node_id + ncomp * f64
            let mut id_buf = [0u8; 4];
            let mut comp_buf = vec![0u8; ncomp * 8];
            for _ in 0..node_count {
                reader.read_exact(&mut id_buf).map_err(|e| SolverError::io(file_name, e))?;
                reader.read_exact(&mut comp_buf).map_err(|e| SolverError::io(file_name, e))?;
                let nid = i32::from_le_bytes(id_buf);
                let mut row = Vec::with_capacity(ncomp);
                for &chunk in comp_buf.as_chunks::<8>().0 {
                    let v = f64::from_le_bytes(chunk);
                    row.push(v);
                }
                if let Ok(u) = u32::try_from(nid) {
                    values.insert(u, row);
                }
            }
        }
        other => {
            return Err(SolverError::ResultParse {
                file: file_name.to_string(),
                line: *line_no,
                message: format!("unsupported 100C result block format flag {other}"),
            });
        }
    }

    Ok(FrdResultBlock {
        name,
        time,
        format_flag: fmt_flag,
        components,
        values,
    })
}

/// Parse an ASCII `-1` result line with fixed-width 10-char node ID (cols 4..13) and
/// fixed-width 12-char floating-point components starting at column 14 (index 13).
fn parse_ascii_result_line(
    s: &str,
    expected_comps: usize,
    file_name: &str,
    line_no: usize,
) -> Result<(u32, Vec<f64>), SolverError> {
    if s.len() < 13 {
        return Err(SolverError::ResultParse {
            file: file_name.to_string(),
            line: line_no,
            message: format!("truncated -1 result record: '{s}'"),
        });
    }
    let nid = s[3..13].trim().parse::<u32>().map_err(|e| SolverError::ResultParse {
        file: file_name.to_string(),
        line: line_no,
        message: format!("invalid node id '{}': {e}", s[3..13].trim()),
    })?;
    let mut vals = parse_fixed_width_floats(&s[13..], file_name, line_no)?;
    if expected_comps > 0 && vals.len() > expected_comps {
        vals.truncate(expected_comps);
    }
    Ok((nid, vals))
}

fn parse_fixed_width_floats(tail: &str, file_name: &str, line_no: usize) -> Result<Vec<f64>, SolverError> {
    let mut out = Vec::new();
    let bytes = tail.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + 12).min(bytes.len());
        let chunk = std::str::from_utf8(&bytes[pos..end]).unwrap_or("").trim();
        if !chunk.is_empty() {
            let v = chunk.parse::<f64>().map_err(|e| SolverError::ResultParse {
                file: file_name.to_string(),
                line: line_no,
                message: format!("invalid float '{chunk}': {e}"),
            })?;
            out.push(v);
        }
        pos += 12;
    }
    Ok(out)
}

/// Convert parsed [`FrdData`] into FieldCraft's unified [`FieldDataset`], computing Von Mises
/// equivalent stress and principal stresses in parallel via `rayon`.
pub fn frd_to_field_dataset(frd: &FrdData) -> FieldDataset {
    let mut node_ids: Vec<u32> = frd.nodes.keys().copied().collect();
    if node_ids.is_empty()
        && let Some(first_block) = frd.nodal_blocks.first()
    {
        node_ids = first_block.values.keys().copied().collect();
    }

    let mut ds = FieldDataset {
        solver: "CalculiX".to_string(),
        time: frd.time,
        node_ids: node_ids.clone(),
        ..FieldDataset::default()
    };

    // Process blocks in file order so the latest increment/step wins for each field name.
    for block in &frd.nodal_blocks {
        let upper = block.name.to_ascii_uppercase();
        if upper == "DISP" || upper == "DISPR" {
            let vecs: Vec<[f64; 3]> = node_ids
                .iter()
                .map(|id| {
                    let v = block.values.get(id);
                    [
                        v.and_then(|r| r.first()).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(1)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(2)).copied().unwrap_or(0.0),
                    ]
                })
                .collect();
            let mag: Vec<f64> = vecs
                .iter()
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .collect();
            ds.nodal_vectors.insert("U".to_string(), vecs);
            ds.nodal_scalars.insert("U_mag".to_string(), mag);
        } else if upper == "STRESS" {
            // CalculiX STRESS components: SXX, SYY, SZZ, SXY, SYZ, SZX (symmetric Cauchy tensor).
            let tensors: Vec<[f64; 6]> = node_ids
                .iter()
                .map(|id| {
                    let v = block.values.get(id);
                    [
                        v.and_then(|r| r.first()).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(1)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(2)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(3)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(4)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(5)).copied().unwrap_or(0.0),
                    ]
                })
                .collect();

            let vm = von_mises_parallel(&tensors);
            let principals = principal_stresses_parallel(&tensors);
            let p1: Vec<f64> = principals.iter().map(|p| p[0]).collect();
            let p2: Vec<f64> = principals.iter().map(|p| p[1]).collect();
            let p3: Vec<f64> = principals.iter().map(|p| p[2]).collect();

            ds.nodal_tensors.insert("S".to_string(), tensors);
            ds.nodal_scalars.insert("von_mises".to_string(), vm);
            ds.nodal_scalars.insert("principal_1".to_string(), p1);
            ds.nodal_scalars.insert("principal_2".to_string(), p2);
            ds.nodal_scalars.insert("principal_3".to_string(), p3);
        } else if upper == "TOSTRAIN" || upper == "STRN" {
            let tensors: Vec<[f64; 6]> = node_ids
                .iter()
                .map(|id| {
                    let v = block.values.get(id);
                    [
                        v.and_then(|r| r.first()).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(1)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(2)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(3)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(4)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(5)).copied().unwrap_or(0.0),
                    ]
                })
                .collect();
            ds.nodal_tensors.insert("E".to_string(), tensors);
        } else if upper == "NDTEMP" {
            let temps: Vec<f64> = node_ids
                .iter()
                .map(|id| block.values.get(id).and_then(|r| r.first()).copied().unwrap_or(0.0))
                .collect();
            ds.nodal_scalars.insert("NT".to_string(), temps);
        } else if upper == "PE" || upper == "PEEQ" {
            let peeq: Vec<f64> = node_ids
                .iter()
                .map(|id| block.values.get(id).and_then(|r| r.first()).copied().unwrap_or(0.0))
                .collect();
            ds.nodal_scalars.insert("PEEQ".to_string(), peeq);
        } else if upper == "FLUX" {
            let flux: Vec<[f64; 3]> = node_ids
                .iter()
                .map(|id| {
                    let v = block.values.get(id);
                    [
                        v.and_then(|r| r.first()).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(1)).copied().unwrap_or(0.0),
                        v.and_then(|r| r.get(2)).copied().unwrap_or(0.0),
                    ]
                })
                .collect();
            ds.nodal_vectors.insert("HFL".to_string(), flux);
        }
    }

    ds
}
