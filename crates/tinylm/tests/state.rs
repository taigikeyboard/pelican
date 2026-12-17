//! The TSLM reader and token-at-a-time scoring against PyTorch
//! (`train/export.py`, float64 over the same int8 weights): a small random
//! model that is committed, and the real one when its file is there.

use std::path::Path;

use tinylm::{Model, State, UNK};

/// BopoMola's parity tolerance, in log10 as there.
const TOLERANCE: f64 = 1e-4;

fn tiny() -> Model {
    Model::from_bytes(include_bytes!("tiny.tslm")).unwrap()
}

/// First token and units of a fixture's text, as ids, and its expected LL.
fn texts(model: &Model, fixture: &str) -> Vec<(u32, Vec<u32>, f64)> {
    let fixture: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let id = |token: &str| model.token(token).unwrap_or(UNK);
    fixture["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|text| {
            let units = text["units"].as_str().unwrap().split(' ').map(id).collect();
            let first = id(text["first"].as_str().unwrap());
            (first, units, text["ll"].as_f64().unwrap())
        })
        .collect()
}

/// Every text one token further at a time, all in one batch.
fn log_likelihoods(model: &Model, texts: &[(u32, Vec<u32>, f64)]) -> Vec<f64> {
    let mut states: Vec<State> = texts
        .iter()
        .map(|(first, ..)| State::start(*first))
        .collect();
    let mut sums = vec![0.0; texts.len()];
    for at in 0..texts.iter().map(|(_, units, _)| units.len()).max().unwrap() {
        let open: Vec<usize> = (0..texts.len())
            .filter(|&i| at < texts[i].1.len())
            .collect();
        let batch: Vec<State> = open.iter().map(|&i| states[i].clone()).collect();
        model.read(&batch);
        for i in open {
            let token = texts[i].1[at];
            sums[i] += model.log_probability(&states[i], token);
            states[i] = model.then(&states[i], token);
        }
    }
    sums
}

fn assert_parity(model: &Model, fixture: &str) {
    let texts = texts(model, fixture);
    let mut worst = 0f64;
    for ((_, units, expected), got) in texts.iter().zip(log_likelihoods(model, &texts)) {
        let error = (got - expected).abs() / std::f64::consts::LN_10;
        worst = worst.max(error);
        assert!(
            error <= TOLERANCE,
            "{} tokens: expected {expected}, got {got} (ln)",
            units.len()
        );
    }
    eprintln!("max |ΔLL| = {worst:.2e} (log10) over {} texts", texts.len());
}

#[test]
fn the_small_model_matches_pytorch() {
    assert_parity(&tiny(), include_str!("tiny.json"));
}

#[test]
fn the_converters_model_matches_pytorch() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/hanlo.tslm");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("skipped: models/hanlo.tslm missing");
        return;
    };
    let model = Model::from_bytes(&bytes).unwrap();
    assert_parity(&model, include_str!("parity-hanlo.json"));
}

#[test]
fn texts_with_one_beginning_share_its_states() {
    let model = tiny();
    let token = |t| model.token(t).unwrap();
    let start = State::start(token("<bos>"));
    assert_eq!(model.read(&[start.clone(), start.clone()]), 1);
    let a = model.then(&start, token("我"));
    assert_eq!(a.id(), model.then(&start, token("我")).id());
    assert_ne!(a.id(), model.then(&start, token("去")).id());
    assert_eq!(model.read(&[start.clone(), a.clone()]), 1);

    let before = model.log_probability(&a, token("去"));
    a.forget_next();
    assert_eq!(model.log_probability(&a, token("去")), before);
}

#[test]
fn a_damaged_file_is_an_error() {
    let bytes = include_bytes!("tiny.tslm");
    assert!(Model::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    assert!(Model::from_bytes(&[&bytes[..], &[0]].concat()).is_err());
    assert!(Model::from_bytes(b"TSLM0002").is_err());
    // The header after the magic: layers, heads, width, all u32.
    for (at, number) in [(8, u32::MAX), (12, 0), (16, 0)] {
        let mut damaged = bytes.to_vec();
        damaged[at..at + 4].copy_from_slice(&number.to_le_bytes());
        assert!(Model::from_bytes(&damaged).is_err(), "{number} at {at}");
    }
}
