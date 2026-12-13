//! Log-likelihood parity with BopoMola's numpy reference
//! (`scripts/tinylm_reference.py` wrote `parity.json` from the same file).
//! Needs the stock model at build/huiyi/tinylm.sjtl (`make huiyi`); the test
//! is skipped when it is missing.

use std::path::Path;

/// BopoMola's parity tolerance (f32 here against its float64).
const TOLERANCE: f64 = 1e-4;

#[test]
fn matches_numpy_reference() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let Ok(bytes) = std::fs::read(root.join("build/huiyi/tinylm.sjtl")) else {
        eprintln!("skipped: build/huiyi/tinylm.sjtl missing (make huiyi)");
        return;
    };
    let model = tinylm::Model::from_bytes(&bytes).unwrap();
    assert_eq!(
        (model.n_layer, model.d, model.ctx, model.vocab_size),
        (8, 512, 64, 10378)
    );
    let fixture: serde_json::Value = serde_json::from_str(include_str!("parity.json")).unwrap();
    let mut worst = 0f64;
    for g in fixture["groups"].as_array().unwrap() {
        let context = model.encode(g["context"].as_str().unwrap());
        let cands: Vec<Vec<u32>> = g["cands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| model.encode(c.as_str().unwrap()))
            .collect();
        let refs: Vec<&[u32]> = cands.iter().map(|c| &c[..]).collect();
        let got = model.ll(&context, &refs).unwrap();
        for (want, got) in g["ll"].as_array().unwrap().iter().zip(got) {
            let diff = (want.as_f64().unwrap() - got).abs();
            worst = worst.max(diff);
            assert!(
                diff <= TOLERANCE,
                "{}: want {want}, got {got}",
                g["context"]
            );
        }
    }
    eprintln!("max |ΔLL| = {worst:.2e} (log10)");
}
