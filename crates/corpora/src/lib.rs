//! The corpora the converter learns from and is scored on, and their fixed
//! document splits. Training (`train-script`) and evaluation (`eval`) read
//! them through this crate, so both see the same train / dev / holdout.

pub mod hanji;
pub mod icorpus;
pub mod lm;
pub mod prose;
pub mod tsbp;

/// Which part of a corpus a document belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Dev,
    Holdout,
}

impl Split {
    /// `dev` or `holdout`, the sets an evaluation may score.
    pub fn parse_scored(name: &str) -> Option<Split> {
        match name {
            "dev" => Some(Split::Dev),
            "holdout" => Some(Split::Holdout),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Dev => "dev",
            Split::Holdout => "holdout",
        }
    }
}

/// 70 % train, 10 % dev, 20 % holdout, by an FNV-1a hash of `salt:id`
/// (stable across platforms and Rust versions). The salt fixes a corpus's
/// split for good.
pub fn split_of(salt: &str, id: &str) -> Split {
    match fnv1a(&format!("{salt}:{id}")) % 10 {
        0 | 1 => Split::Holdout,
        2 => Split::Dev,
        _ => Split::Train,
    }
}

/// 64-bit FNV-1a.
pub fn fnv1a(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_fixed_and_about_70_10_20() {
        let ids: Vec<String> = (0..10_000).map(|i| i.to_string()).collect();
        let count = |s| ids.iter().filter(|id| split_of("salt", id) == s).count();
        assert!((6_700..7_300).contains(&count(Split::Train)));
        assert!((800..1_200).contains(&count(Split::Dev)));
        assert!((1_800..2_200).contains(&count(Split::Holdout)));
        assert_eq!(split_of("salt", "7"), split_of("salt", "7"));
    }
}
