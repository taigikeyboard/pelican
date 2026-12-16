//! `cargo run -p segmenter --example convert -- <index.tsv> <text>...`
//!
//! Prints each text's conversion, then its words as `typed/Hanji/TL`.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((path, texts)) = args.split_first() else {
        eprintln!("usage: convert <index.tsv> <text>...");
        std::process::exit(2);
    };
    let tsv = std::fs::read_to_string(path).expect("read index");
    let index = segmenter::Index::from_tsv(&tsv).expect("parse index");
    for text in texts {
        let analysis = segmenter::convert(&index, None, text);
        let words: Vec<String> = analysis
            .tokens
            .iter()
            .filter(|t| t.kind != segmenter::TokenKind::Space)
            .map(|t| match t.candidates.first() {
                Some(c) => format!("{}/{}/{}", t.surface, c.hanzi, c.tl),
                None => t.surface.clone(),
            })
            .collect();
        println!("{}\n  {}", analysis.text(), words.join(" | "));
    }
}
