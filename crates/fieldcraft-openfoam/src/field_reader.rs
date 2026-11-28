//! Native ASCII and IEEE-754 binary OpenFOAM `volScalarField` & `volVectorField` parser
//! (eliminating external converters such as `foamToVTK`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fieldcraft_solver_api::SolverError;

/// Parsed OpenFOAM scalar field (`internalField` + per-patch `boundaryField` values).
#[derive(Debug, Clone, PartialEq)]
pub struct VolScalarField {
    pub name: String,
    pub internal: Vec<f64>,
    pub boundary: BTreeMap<String, Vec<f64>>,
}

/// Parsed OpenFOAM vector field (`internalField` + per-patch `boundaryField` vectors).
#[derive(Debug, Clone, PartialEq)]
pub struct VolVectorField {
    pub name: String,
    pub internal: Vec<[f64; 3]>,
    pub boundary: BTreeMap<String, Vec<[f64; 3]>>,
}

/// Locate the highest numeric time directory (`> 0`) inside `case_dir`.
pub fn find_latest_time_dir(case_dir: &Path) -> Result<(f64, PathBuf), SolverError> {
    let entries = std::fs::read_dir(case_dir)
        .map_err(|e| SolverError::io(case_dir.display().to_string(), e))?;

    let mut best: Option<(f64, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Ok(t) = name.parse::<f64>()
            && t.is_finite()
            && t > 0.0
            && best.as_ref().is_none_or(|(bt, _)| t > *bt)
        {
            best = Some((t, path));
        }
    }

    best.ok_or_else(|| SolverError::ResultParse {
        file: case_dir.display().to_string(),
        line: 0,
        message: "no positive numeric OpenFOAM time directory found after run".to_string(),
    })
}

/// Parse an OpenFOAM `volScalarField` file (ASCII or binary) with expected `n_cells` internal cells.
pub fn read_vol_scalar_field(path: &Path, n_cells: usize) -> Result<VolScalarField, SolverError> {
    let file_str = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| SolverError::io(&file_str, e))?;
    parse_vol_scalar_bytes(&bytes, &file_str, n_cells)
}

/// Parse an OpenFOAM `volVectorField` file (ASCII or binary) with expected `n_cells` internal cells.
pub fn read_vol_vector_field(path: &Path, n_cells: usize) -> Result<VolVectorField, SolverError> {
    let file_str = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| SolverError::io(&file_str, e))?;
    parse_vol_vector_bytes(&bytes, &file_str, n_cells)
}

fn is_binary_header(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(2048)];
    let text = String::from_utf8_lossy(head);
    text.lines().any(|l| {
        let t = l.trim();
        t.starts_with("format") && t.contains("binary")
    })
}

fn extract_object_name(bytes: &[u8]) -> String {
    let head = &bytes[..bytes.len().min(2048)];
    let text = String::from_utf8_lossy(head);
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("object") {
            let name = rest.trim().trim_end_matches(';').trim();
            if !name.is_empty() {
                return name.to_string();
            }
        }
    }
    "field".to_string()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Parse `volScalarField` from raw bytes (handles both `ascii` and IEEE-754 `binary`).
pub fn parse_vol_scalar_bytes(
    bytes: &[u8],
    file_name: &str,
    n_cells: usize,
) -> Result<VolScalarField, SolverError> {
    let name = extract_object_name(bytes);
    let binary = is_binary_header(bytes);

    let pos = find_subslice(bytes, b"internalField").ok_or_else(|| SolverError::ResultParse {
        file: file_name.to_string(),
        line: 1,
        message: "missing 'internalField' entry in volScalarField".to_string(),
    })?;
    let after = &bytes[pos + b"internalField".len()..];
    let internal = parse_scalar_field_payload(after, binary, n_cells, file_name)?;

    let boundary = parse_scalar_boundary_field(bytes, binary);

    Ok(VolScalarField {
        name,
        internal,
        boundary,
    })
}

/// Parse `volVectorField` from raw bytes (handles both `ascii` and IEEE-754 `binary`).
pub fn parse_vol_vector_bytes(
    bytes: &[u8],
    file_name: &str,
    n_cells: usize,
) -> Result<VolVectorField, SolverError> {
    let name = extract_object_name(bytes);
    let binary = is_binary_header(bytes);

    let pos = find_subslice(bytes, b"internalField").ok_or_else(|| SolverError::ResultParse {
        file: file_name.to_string(),
        line: 1,
        message: "missing 'internalField' entry in volVectorField".to_string(),
    })?;
    let after = &bytes[pos + b"internalField".len()..];
    let internal = parse_vector_field_payload(after, binary, n_cells, file_name)?;

    Ok(VolVectorField {
        name,
        internal,
        boundary: BTreeMap::new(),
    })
}

fn parse_scalar_field_payload(
    slice: &[u8],
    binary: bool,
    fallback_len: usize,
    file_name: &str,
) -> Result<Vec<f64>, SolverError> {
    let trimmed = trim_ascii_start(slice);
    if let Some(rest) = trimmed.strip_prefix(b"uniform") {
        let s = String::from_utf8_lossy(&rest[..rest.len().min(64)]);
        let tok = s.trim_start().split([';', ' ', '\n', '\r', '\t']).next().unwrap_or("");
        let val = tok.parse::<f64>().map_err(|e| SolverError::ResultParse {
            file: file_name.to_string(),
            line: 0,
            message: format!("invalid uniform scalar '{tok}': {e}"),
        })?;
        return Ok(vec![val; fallback_len.max(1)]);
    }

    if let Some(rest) = trimmed.strip_prefix(b"nonuniform") {
        let lparen = rest
            .iter()
            .position(|&b| b == b'(')
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: "missing '(' in nonuniform scalar list".to_string(),
            })?;
        let header_before_paren = String::from_utf8_lossy(&rest[..lparen]);
        let count: usize = header_before_paren
            .split_whitespace()
            .rev()
            .find_map(|tok| tok.parse::<usize>().ok())
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: format!("missing element count before '(' in '{header_before_paren}'"),
            })?;
        let data = &rest[lparen + 1..];
        if binary {
            let need = count * 8;
            if data.len() < need {
                return Err(SolverError::ResultParse {
                    file: file_name.to_string(),
                    line: 0,
                    message: format!("truncated binary scalar list: need {need} bytes, have {}", data.len()),
                });
            }
            let out: Vec<f64> = data[..need]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&chunk| f64::from_le_bytes(chunk))
                .collect();
            return Ok(out);
        } else {
            let rparen = data
                .iter()
                .position(|&b| b == b')')
                .ok_or_else(|| SolverError::ResultParse {
                    file: file_name.to_string(),
                    line: 0,
                    message: "missing ')' closing ASCII scalar list".to_string(),
                })?;
            let text = String::from_utf8_lossy(&data[..rparen]);
            let mut out = Vec::with_capacity(count);
            for tok in text.split_whitespace() {
                let v = tok.parse::<f64>().map_err(|e| SolverError::ResultParse {
                    file: file_name.to_string(),
                    line: 0,
                    message: format!("invalid scalar '{tok}': {e}"),
                })?;
                out.push(v);
            }
            return Ok(out);
        }
    }

    Err(SolverError::ResultParse {
        file: file_name.to_string(),
        line: 0,
        message: "expected 'uniform' or 'nonuniform' after internalField".to_string(),
    })
}

fn parse_vector_field_payload(
    slice: &[u8],
    binary: bool,
    fallback_len: usize,
    file_name: &str,
) -> Result<Vec<[f64; 3]>, SolverError> {
    let trimmed = trim_ascii_start(slice);
    if let Some(rest) = trimmed.strip_prefix(b"uniform") {
        let lparen = rest
            .iter()
            .position(|&b| b == b'(')
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: "missing '(' in uniform vector".to_string(),
            })?;
        let after_l = &rest[lparen + 1..];
        let rparen = after_l
            .iter()
            .position(|&b| b == b')')
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: "missing ')' in uniform vector".to_string(),
            })?;
        let text = String::from_utf8_lossy(&after_l[..rparen]);
        let nums: Vec<f64> = text
            .split_whitespace()
            .map(|t| t.parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: format!("invalid uniform vector component: {e}"),
            })?;
        if nums.len() != 3 {
            return Err(SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: format!("expected 3 components in uniform vector, got {}", nums.len()),
            });
        }
        return Ok(vec![[nums[0], nums[1], nums[2]]; fallback_len.max(1)]);
    }

    if let Some(rest) = trimmed.strip_prefix(b"nonuniform") {
        let lparen = rest
            .iter()
            .position(|&b| b == b'(')
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: "missing '(' in nonuniform vector list".to_string(),
            })?;
        let header_before_paren = String::from_utf8_lossy(&rest[..lparen]);
        let count: usize = header_before_paren
            .split_whitespace()
            .rev()
            .find_map(|tok| tok.parse::<usize>().ok())
            .ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: format!("missing vector count before '(' in '{header_before_paren}'"),
            })?;
        let data = &rest[lparen + 1..];
        if binary {
            let need = count * 24;
            if data.len() < need {
                return Err(SolverError::ResultParse {
                    file: file_name.to_string(),
                    line: 0,
                    message: format!("truncated binary vector list: need {need} bytes, have {}", data.len()),
                });
            }
            let mut out = Vec::with_capacity(count);
            for chunk in data[..need].as_chunks::<24>().0 {
                let x = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let y = f64::from_le_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
                ]);
                let z = f64::from_le_bytes([
                    chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
                ]);
                out.push([x, y, z]);
            }
            return Ok(out);
        } else {
            // Find matching closing ')' at parenthesis depth 0 (each vector is `(vx vy vz)`).
            let mut depth = 1usize;
            let mut end_idx = None;
            for (i, &b) in data.iter().enumerate() {
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    depth -= 1;
                    if depth == 0 {
                        end_idx = Some(i);
                        break;
                    }
                }
            }
            let rparen = end_idx.ok_or_else(|| SolverError::ResultParse {
                file: file_name.to_string(),
                line: 0,
                message: "unterminated ASCII vector list".to_string(),
            })?;
            let text = String::from_utf8_lossy(&data[..rparen]);
            let mut out = Vec::with_capacity(count);
            let mut cur = [0.0_f64; 3];
            let mut comp = 0usize;
            for tok in text.split(|c: char| c.is_ascii_whitespace() || c == '(' || c == ')') {
                if tok.is_empty() {
                    continue;
                }
                let v = tok.parse::<f64>().map_err(|e| SolverError::ResultParse {
                    file: file_name.to_string(),
                    line: 0,
                    message: format!("invalid vector component '{tok}': {e}"),
                })?;
                cur[comp] = v;
                comp += 1;
                if comp == 3 {
                    out.push(cur);
                    comp = 0;
                }
            }
            return Ok(out);
        }
    }

    Err(SolverError::ResultParse {
        file: file_name.to_string(),
        line: 0,
        message: "expected 'uniform' or 'nonuniform' after internalField".to_string(),
    })
}

fn parse_scalar_boundary_field(bytes: &[u8], binary: bool) -> BTreeMap<String, Vec<f64>> {
    let mut map = BTreeMap::new();
    let Some(bf_pos) = find_subslice(bytes, b"boundaryField") else {
        return map;
    };
    let tail = &bytes[bf_pos + b"boundaryField".len()..];
    let Some(open) = tail.iter().position(|&b| b == b'{') else {
        return map;
    };
    let body = &tail[open + 1..];
    let mut i = 0usize;
    while i < body.len() {
        while i < body.len() && body[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= body.len() || body[i] == b'}' {
            break;
        }
        // Skip comments
        if i + 1 < body.len() && body[i] == b'/' && body[i + 1] == b'/' {
            while i < body.len() && body[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let name_start = i;
        while i < body.len() && !body[i].is_ascii_whitespace() && body[i] != b'{' {
            i += 1;
        }
        let patch_name = String::from_utf8_lossy(&body[name_start..i]).trim().to_string();
        while i < body.len() && body[i] != b'{' && body[i] != b'}' {
            i += 1;
        }
        if i >= body.len() || body[i] != b'{' {
            break;
        }
        i += 1;
        let block_start = i;
        let mut depth = 1usize;
        while i < body.len() && depth > 0 {
            if body[i] == b'{' {
                depth += 1;
            } else if body[i] == b'}' {
                depth -= 1;
            }
            i += 1;
        }
        let block = &body[block_start..i.saturating_sub(1)];
        if let Some(val_pos) = find_subslice(block, b"value")
            && let Ok(vals) = parse_scalar_field_payload(&block[val_pos + 5..], binary, 1, &patch_name)
        {
            map.insert(patch_name, vals);
        }
    }
    map
}

fn trim_ascii_start(mut b: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = b.split_first() {
        if first.is_ascii_whitespace() {
            b = rest;
        } else {
            break;
        }
    }
    b
}
