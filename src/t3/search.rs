use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;

/// Extracts unique adjacent CJK character bigrams (after NFC normalization) across Hiragana,
/// Katakana, CJK Unified/Extension-A/Compatibility Ideographs, and Hangul Syllables for the
/// `orchestration_v2_message_cjk_search` `unicode61` FTS5 index.
pub fn compute_cjk_bigrams(text: &str) -> Option<String> {
    if !text.chars().any(|c| (c as u32) >= 0x1100) {
        return None;
    }
    let normalized: String = text.nfc().collect();
    let mut seen: HashSet<(char, char)> = HashSet::new();
    let mut pairs: Vec<String> = Vec::new();
    let mut prev_cjk: Option<char> = None;

    for ch in normalized.chars() {
        if is_t3_cjk_char(ch) {
            if let Some(prev) = prev_cjk
                && seen.insert((prev, ch))
            {
                let mut pair = String::with_capacity(prev.len_utf8() + ch.len_utf8());
                pair.push(prev);
                pair.push(ch);
                pairs.push(pair);
            }
            prev_cjk = Some(ch);
        } else {
            prev_cjk = None;
        }
    }

    if pairs.is_empty() {
        None
    } else {
        Some(pairs.join(" "))
    }
}

/// Computes T3 Code's `search_text` column value (plain readable text with smart apostrophes normalized).
pub fn compute_search_text(text: &str) -> String {
    text.replace(['\u{2018}', '\u{2019}'], "'")
}

fn is_t3_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3041..=0x3096
            | 0x309D..=0x309F
            | 0x30A1..=0x30FA
            | 0x30FC..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_produces_no_cjk_bigrams() {
        assert_eq!(compute_cjk_bigrams("Hello, world! 123"), None);
    }

    #[test]
    fn cjk_extracts_unique_adjacent_pairs() {
        assert_eq!(
            compute_cjk_bigrams("東京東京タワー"),
            Some("東京 京東 京タ タワ ワー".to_string())
        );
    }

    #[test]
    fn single_cjk_char_produces_none() {
        assert_eq!(compute_cjk_bigrams("a 東 b"), None);
    }
}
