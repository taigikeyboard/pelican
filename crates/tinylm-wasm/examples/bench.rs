//! Native timing of the same synthetic batches the browser page runs:
//! `cargo run --release -p tinylm-wasm --example bench [build/huiyi/tinylm.sjtl]`.

use std::time::Instant;

/// (context tokens, candidates, candidate tokens); context + candidate +
/// [BOS] ≤ 64.
pub const CONFIGS: &[(usize, usize, usize)] = &[
    (0, 1, 63),
    (0, 4, 63),
    (0, 8, 63),
    (0, 16, 63),
    (31, 8, 32),
    (31, 16, 32),
    (47, 16, 16),
    (0, 8, 20),
];

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or("build/huiyi/tinylm.sjtl".into());
    let t = Instant::now();
    let model = tinylm::Model::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
    println!("load {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    for &(ctx, n, len) in CONFIGS {
        let mut times = Vec::new();
        for rep in 0..7 {
            let t = Instant::now();
            std::hint::black_box(tinylm_wasm::synthetic(&model, ctx, n, len, rep).unwrap());
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        // Tokens the forward pass runs: a candidate's last token is never input.
        let tokens = 1 + ctx + n * (len - 1);
        println!(
            "context {ctx:>2} + {n:>2} × {len:>2}: median {:>7.1} ms, min {:>7.1} ms ({:.0} forward tokens/s)",
            times[3],
            times[0],
            tokens as f64 / times[3] * 1e3
        );
    }
}
