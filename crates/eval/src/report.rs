//! Per-form totals and the rows file every run writes.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use crate::score::{Form, ScriptCounts, Sentence};

const TOP_SUBSTITUTIONS: usize = 15;

/// One row per sentence and form: `form id text_right hanji hanji_errors
/// input output gold`. `text_right` is the run's sentence measure (`compare`
/// pairs on it): every Hanji right, for tsbp all the text shown. Rename it
/// when its meaning changes, so `compare` refuses rows of the old one. `gold`
/// is the expected Hanji (tsbp / iCorpus: the gold words, a romanized one in
/// its reading).
pub struct Rows(BufWriter<File>);

/// The typed input, the converter's output and the expected Hanji of a row.
pub struct Texts<'a> {
    pub input: &'a str,
    pub output: &'a str,
    pub gold: &'a str,
}

impl Rows {
    pub const HEADER: &str = "form\tid\ttext_right\thanji\thanji_errors\tinput\toutput\tgold";

    pub fn create(path: &str) -> io::Result<Rows> {
        let mut out = BufWriter::new(File::create(path)?);
        writeln!(out, "{}", Self::HEADER)?;
        Ok(Rows(out))
    }

    pub fn write(
        &mut self,
        form: Form,
        id: &str,
        exact: bool,
        sentence: &Sentence,
        text: Texts,
    ) -> io::Result<()> {
        let Texts {
            input,
            output,
            gold,
        } = text;
        let clean = |s: &str| s.replace(['\t', '\n'], " ");
        writeln!(
            self.0,
            "{}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}",
            form.name(),
            u8::from(exact),
            sentence.counts.hanji,
            sentence.counts.hanji_errors,
            clean(input),
            clean(output),
            clean(gold)
        )
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// Totals of one form. `script` is printed only when some sentence carried
/// script counts.
#[derive(Default)]
pub struct Totals {
    sentences: usize,
    exact: usize,
    /// Sentences with gold Hanji, and those whose Hanji all match: a
    /// sentence the author wrote all romanized has no Hanji to get right.
    hanji_sentences: usize,
    hanji_exact: usize,
    boundaries_exact: usize,
    counts: crate::score::Counts,
    script: ScriptCounts,
    substitutions: HashMap<(char, char), usize>,
}

impl Totals {
    pub fn add(&mut self, sentence: Sentence, exact: bool, script: Option<ScriptCounts>) {
        self.sentences += 1;
        self.exact += usize::from(exact);
        if sentence.counts.hanji > 0 {
            self.hanji_sentences += 1;
            self.hanji_exact += usize::from(sentence.hanji_exact());
        }
        self.boundaries_exact += usize::from(sentence.boundaries_exact());
        self.counts += sentence.counts;
        if let Some(s) = script {
            self.script += s;
        }
        for pair in sentence.substitutions {
            *self.substitutions.entry(pair).or_default() += 1;
        }
    }

    pub fn print(&self, form: Form) {
        let c = &self.counts;
        let both = c.boundaries_both;
        let precision = percent(both, both + c.boundaries_extra);
        let recall = percent(both, both + c.boundaries_missed);
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        println!("\n[{}]", form.name());
        println!(
            "hanji characters     {:.1}% ({} errors / {})",
            100.0 - percent(c.hanji_errors, c.hanji),
            c.hanji_errors,
            c.hanji
        );
        println!(
            "sentences exact      {:.1}% hanji (of {} sentences with Hanji)",
            percent(self.hanji_exact, self.hanji_sentences),
            self.hanji_sentences
        );
        if self.script.all.1 > 0 {
            println!(
                "sentences exact      {:.1}% Han-Lo (the text shown)",
                percent(self.exact, self.sentences)
            );
            let s = &self.script;
            let rate = |(right, total): (usize, usize)| {
                format!("{:.1}% ({right} / {total})", percent(right, total))
            };
            println!("script, all words    {}", rate(s.all));
            println!("script, romanized    {}", rate(s.romanized));
            println!("script, one reading  {}", rate(s.single_reading));
        }
        println!("word boundaries      P {precision:.1}%  R {recall:.1}%  F1 {f1:.1}%");
        println!(
            "sentence boundaries  {:.1}%",
            percent(self.boundaries_exact, self.sentences)
        );
        let mut substitutions: Vec<_> = self.substitutions.iter().collect();
        substitutions.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top: Vec<String> = substitutions
            .into_iter()
            .take(TOP_SUBSTITUTIONS)
            .map(|((output, gold), count)| format!("{output}→{gold} {count}"))
            .collect();
        println!("top substitutions    {}", top.join("  "));
    }
}

pub fn percent(n: usize, d: usize) -> f64 {
    if d == 0 {
        0.0
    } else {
        100.0 * n as f64 / d as f64
    }
}
