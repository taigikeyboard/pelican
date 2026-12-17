//! Paired comparison of two runs' rows on sentence exact match, per form:
//! fixes (wrong → right), breaks (right → wrong), the exact two-sided
//! McNemar p over the discordant pairs, and breaks ÷ fixes — the numbers
//! BopoMola's release notes gate on.

use std::collections::{BTreeMap, HashMap};
use std::error::Error;

use crate::report::Rows;

/// Above this share of rows without a partner, or of pairs typed
/// differently, the runs are of different data or one is unfinished, not of
/// one data set with a few ties reordered.
const MAX_LEFT_OUT_PERCENT: usize = 1;

pub fn run(base: &str, new: &str) -> Result<(), Box<dyn Error>> {
    let base = read(base)?;
    let new = read(new)?;
    let mut forms: BTreeMap<&str, Pairs> = BTreeMap::new();
    let mut unpaired = 0;
    let mut paired = 0;
    let mut other_input = 0;
    for ((form, id), (b, base_input)) in &base {
        let Some((n, new_input)) = new.get(&(form.clone(), id.clone())) else {
            unpaired += 1;
            continue;
        };
        paired += 1;
        if base_input != new_input {
            other_input += 1;
            continue;
        }
        let (b, n) = (*b, *n);
        let p = forms.entry(form.as_str()).or_default();
        p.total += 1;
        p.base_right += usize::from(b);
        p.new_right += usize::from(n);
        p.fixes += usize::from(!b && n);
        p.breaks += usize::from(b && !n);
    }
    unpaired += new.keys().filter(|k| !base.contains_key(*k)).count();
    if unpaired * 100 > paired * MAX_LEFT_OUT_PERCENT {
        return Err(format!(
            "{unpaired} rows are in one run only, {paired} in both: a run is unfinished or \
             scored other sentences; rerun it"
        )
        .into());
    }
    if unpaired > 0 {
        println!("unpaired rows  {unpaired} (left out)");
    }
    // tsbp ids and typed readings follow the index. A reordered index moves
    // a few (a toneless romanized word whose tones tie, `liang-liang`);
    // a different dictionary or corpus moves many, and the pairing is void.
    if other_input * 100 > paired * MAX_LEFT_OUT_PERCENT {
        return Err(format!(
            "{other_input} of {paired} pairs typed different input: the runs scored different \
             sentences (dictionary or corpus changed); rerun the base on the same data"
        )
        .into());
    }
    if other_input > 0 {
        println!("pairs typed differently  {other_input} (left out)");
    }
    for (form, p) in forms {
        let ratio = if p.fixes == 0 {
            "–".to_owned()
        } else {
            format!("{:.2}", p.breaks as f64 / p.fixes as f64)
        };
        println!(
            "[{form}] sentences {}  exact {} → {}  fixes {}  breaks {}  McNemar p {:.3e}  breaks÷fixes {ratio}",
            p.total,
            p.base_right,
            p.new_right,
            p.fixes,
            p.breaks,
            mcnemar_exact(p.fixes, p.breaks)
        );
    }
    Ok(())
}

#[derive(Default)]
struct Pairs {
    total: usize,
    base_right: usize,
    new_right: usize,
    fixes: usize,
    breaks: usize,
}

/// (form, id) → (exact, input), from a rows file.
type Runs = HashMap<(String, String), (bool, String)>;

fn read(path: &str) -> Result<Runs, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some(Rows::HEADER) {
        return Err(format!("{path}: not a rows file (header differs)").into());
    }
    let mut rows = HashMap::new();
    for (n, line) in lines.enumerate() {
        let mut f = line.split('\t');
        let (Some(form), Some(id), Some(exact), Some(input)) =
            (f.next(), f.next(), f.next(), f.nth(2))
        else {
            return Err(format!("{path}: line {}: too few fields", n + 2).into());
        };
        let key = (form.to_owned(), id.to_owned());
        if rows.insert(key, (exact == "1", input.to_owned())).is_some() {
            return Err(format!("{path}: line {}: {form} {id} repeats", n + 2).into());
        }
    }
    Ok(rows)
}

/// Exact two-sided McNemar test: P of a split at least as uneven as
/// `b` / `c` among `b + c` fair coin flips.
pub fn mcnemar_exact(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    // Σ_{i ≤ k} C(n, i) / 2ⁿ, in logs: C(n, i) grows from C(n, 0) = 1.
    let mut log_c = 0.0f64;
    let mut sum = 0.0f64;
    let half = -(n as f64) * std::f64::consts::LN_2;
    for i in 0..=k {
        if i > 0 {
            log_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        sum += (log_c + half).exp();
    }
    (2.0 * sum).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcnemar_matches_the_binomial_tail() {
        // trace: n = 10, k = 1 → (C(10,0) + C(10,1)) / 1024 × 2 = 22 / 1024.
        assert!((mcnemar_exact(9, 1) - 22.0 / 1024.0).abs() < 1e-12);
        assert_eq!(mcnemar_exact(0, 0), 1.0);
        assert_eq!(mcnemar_exact(5, 5), 1.0);
        // trace: n = 3, k = 0 → 2 × 1/8.
        assert!((mcnemar_exact(0, 3) - 0.25).abs() < 1e-12);
    }
}
