//! `cargo run -p segmenter --example segment -- <index.tsv> <text>...`
//!
//! Prints each text's tokens as `surface/tl`, one text per line.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((path, texts)) = args.split_first() else {
        eprintln!("usage: segment <index.tsv> <text>...");
        std::process::exit(2);
    };
    let tsv = std::fs::read_to_string(path).expect("read index");
    let index = segmenter::Index::from_tsv(&tsv).expect("parse index");
    for text in texts {
        let analysis = segmenter::segment(&index, text);
        let line: Vec<String> = analysis
            .tokens
            .iter()
            .map(|t| match &t.tl {
                Some(tl) if t.surface != *tl => format!("{}/{tl}", t.surface),
                _ => t.surface.clone(),
            })
            .collect();
        println!("{}", line.join(" | "));
    }
}
