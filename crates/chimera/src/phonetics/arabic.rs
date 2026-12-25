//! Arabic (Modern Standard) spelling → the inventory, for Speak and Sing (docs/arabic.md).
//!
//! Arabic writes its short vowels as marks (tashkeel) that most text leaves out. A word with its
//! marks is read exactly as written; letters without them get the marks a small character model
//! predicts from the whole line ([`super::arabic_diacritizer`]), so plain text reads too. The
//! words a speller writes without the long vowel they say (هذا, ذلك, لكن, الله) come from a short
//! list first.
//!
//! What the reading does: short and long vowels, sukun, shadda (a doubled consonant), tanween,
//! the article's lam silent before a sun letter, hamzat al-wasl (silent after a vowel, ʔa or ʔi at
//! a phrase's start), ta marbuta, the pausal form at a phrase's end (waqf: no final short vowel,
//! -an as aː, ة silent), the emphatics ص ض ط ظ with q, χ, ʁ and r darkening the a beside them
//! ([ɑ]), the lam of الله dark ([ɫ]) after a or u, and the stress rule of MSA (a final
//! superheavy syllable, else a heavy penult, else the antepenult).

use super::arabic_diacritizer;
use super::syllables::{syllabify_with, FrontEnd};
use super::{Intonation, Phrase, Segment, Syllable};

// ----------------------------------------------------------------------------- letters and marks

const FATHA: char = '\u{64E}';
const DAMMA: char = '\u{64F}';
const KASRA: char = '\u{650}';
const SUKUN: char = '\u{652}';
const SHADDA: char = '\u{651}';
const FATHATAN: char = '\u{64B}';
const DAMMATAN: char = '\u{64C}';
const KASRATAN: char = '\u{64D}';
const DAGGER_ALIF: char = '\u{670}';
const TATWEEL: char = '\u{640}';

/// An Arabic letter (the base block, alif wasla, and the Persian kaf and yeh a keyboard may give).
pub fn is_letter(c: char) -> bool {
    matches!(c, '\u{621}'..='\u{63A}' | '\u{641}'..='\u{64A}' | '\u{671}' | '\u{6A9}' | '\u{6CC}')
}

/// A mark written on a letter: the vowels, tanween, shadda, sukun, the dagger alif, and the madda
/// and hamza that some text writes as marks.
pub fn is_mark(c: char) -> bool {
    matches!(c, '\u{64B}'..='\u{655}' | '\u{670}')
}

/// Whether a text has Arabic letters (Speak's router).
pub fn contains_arabic(s: &str) -> bool {
    s.chars().any(|c| is_letter(c) || ascii_digit(c).is_some())
}

/// One keyboard's letter as another's: Persian kaf and yeh, and letters with a separate hamza or
/// madda mark joined into one letter.
fn normalize_letters(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            TATWEEL => {}
            '\u{6A9}' => out.push('\u{643}'),
            '\u{6CC}' => out.push('\u{64A}'),
            '\u{653}' if out.ends_with('\u{627}') => {
                out.pop();
                out.push('\u{622}');
            }
            '\u{654}' if out.ends_with('\u{627}') => {
                out.pop();
                out.push('\u{623}');
            }
            '\u{655}' if out.ends_with('\u{627}') => {
                out.pop();
                out.push('\u{625}');
            }
            '\u{654}' if out.ends_with('\u{648}') => {
                out.pop();
                out.push('\u{624}');
            }
            '\u{654}' if out.ends_with('\u{64A}') || out.ends_with('\u{649}') => {
                out.pop();
                out.push('\u{626}');
            }
            _ => out.push(c),
        }
    }
    out
}

/// Words spelt without a long vowel they say, and two whose spelling is otherwise misleading: their
/// written-out forms, used when the word is typed without marks.
const LEXICON: &[(&str, &str)] = &[
    ("هذا", "هٰذَا"),
    ("هذه", "هٰذِهِ"),
    ("هذان", "هٰذَانِ"),
    ("هذين", "هٰذَيْنِ"),
    ("هؤلاء", "هٰؤُلَاءِ"),
    ("ذلك", "ذٰلِكَ"),
    ("لكن", "لٰكِنْ"),
    ("لكنّ", "لٰكِنَّ"),
    ("الله", "اللّٰه"),
    ("لله", "لِلّٰهِ"),
    ("بالله", "بِاللّٰهِ"),
    ("والله", "وَاللّٰهِ"),
    ("إله", "إِلٰه"),
    ("الرحمن", "الرَّحْمٰن"),
    ("رحمن", "رَحْمٰن"),
    ("طه", "طٰهٰ"),
    ("مائة", "مِئَة"),
    ("الذي", "الَّذِي"),
    ("التي", "الَّتِي"),
    ("الذين", "الَّذِينَ"),
    ("أولئك", "أُلٰئِكَ"),
    ("أولو", "أُلُو"),
    ("عمرو", "عَمْر"),
];

// ----------------------------------------------------------------------------- preparing text

/// A letter (or another character) of the prepared text, with its marks.
#[derive(Clone, Debug)]
struct Ch {
    c: char,
    marks: String,
    /// the marks came from the model, not from the writer
    predicted: bool,
}

/// Text → the same text with every Arabic letter's marks filled in (the writer's kept, the rest
/// predicted), the listed words written out, and, when `pausal` says so, each phrase's last word
/// in its pausal form. `pausal`: `All` for speech (every phrase ends in waqf), `Predicted` for song
/// (a final vowel the writer typed is sung).
pub fn prepare(text: &str, pausal: Pausal) -> String {
    let text = normalize_letters(text);
    let text = written_out(&text);
    let mut chars = split_marks(&text);
    fill_marks(&mut chars);
    helping_vowels(&mut chars);
    if pausal != Pausal::None {
        pausal_forms(&mut chars, pausal);
    }
    let mut out = String::with_capacity(text.len() * 2);
    for ch in chars {
        out.push(ch.c);
        out.push_str(&ch.marks);
    }
    out
}

/// Text → the same text with its marks filled in, for the writer to see and correct (the Vowel marks
/// button): the model's marks on every letter the writer left bare, the helping vowels between
/// words, and the listed words' marks where they keep the writer's letters (هذا → هٰذَا, but
/// عمرو keeps its و). Nothing else changes: no pausal forms, no letters added or dropped, so
/// reading the result gives what reading the bare text did, short of the phrase ends.
pub fn tashkeel(text: &str) -> String {
    let text = normalize_letters(text);
    let text = written_out_where(&text, |word, full| strip_marks(full) == word);
    let mut chars = split_marks(&text);
    fill_marks(&mut chars);
    helping_vowels(&mut chars);
    // a phrase's last ي or و stays bare, as reading would leave it (the marks shown become the
    // writer's, which reading keeps)
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && !is_phrase_punct(chars[j].c) {
            j += 1;
        }
        if let Some(last) = (i..j).rev().find(|&k| is_letter(chars[k].c)) {
            bare_final_long_vowel(&mut chars, last);
        }
        i = j + 1;
    }
    let mut out = String::with_capacity(text.len() * 2);
    for ch in chars {
        out.push(ch.c);
        out.push_str(&ch.marks);
    }
    out
}

fn strip_marks(s: &str) -> String {
    s.chars().filter(|&c| !is_mark(c)).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pausal {
    None,
    Predicted,
    All,
}

/// The listed words, typed without marks, written out.
fn written_out(text: &str) -> String {
    written_out_where(text, |_, _| true)
}

/// `written_out`, for the listed words `keep(word, full)` accepts.
fn written_out_where(text: &str, keep: impl Fn(&str, &str) -> bool) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        if is_letter(cs[i]) {
            let mut j = i;
            while j < cs.len() && (is_letter(cs[j]) || is_mark(cs[j])) {
                j += 1;
            }
            let word: String = cs[i..j].iter().collect();
            let bare = !word.chars().any(is_mark);
            match LEXICON.iter().find(|(w, full)| bare && *w == word && keep(w, full)) {
                Some((_, full)) => out.push_str(full),
                None => out.push_str(&word),
            }
            i = j;
        } else {
            out.push(cs[i]);
            i += 1;
        }
    }
    out
}

fn split_marks(text: &str) -> Vec<Ch> {
    let mut out: Vec<Ch> = Vec::new();
    for c in text.chars() {
        if is_mark(c) {
            if let Some(last) = out.last_mut().filter(|l| is_letter(l.c)) {
                last.marks.push(c);
            }
        } else {
            out.push(Ch { c, marks: String::new(), predicted: false });
        }
    }
    out
}

/// Whether a letter's marks say its vowel (a vowel, tanween or sukun; shadda alone doesn't).
fn has_vowel_mark(marks: &str) -> bool {
    marks.chars().any(|m| matches!(m, FATHA | DAMMA | KASRA | SUKUN | FATHATAN | DAMMATAN | KASRATAN | DAGGER_ALIF))
}

/// Letters that are long vowels or silent more often than not carry no mark of their own.
fn takes_no_mark(c: char) -> bool {
    matches!(c, '\u{627}' | '\u{649}' | '\u{622}')
}

/// Every letter without a vowel mark gets the model's (the whole line is its context).
fn fill_marks(chars: &mut [Ch]) {
    let wants = chars.iter().any(|ch| is_letter(ch.c) && !takes_no_mark(ch.c) && !has_vowel_mark(&ch.marks));
    if !wants {
        return;
    }
    let mut start = 0;
    while start < chars.len() {
        let mut end = start;
        while end < chars.len() && chars[end].c != '\n' {
            end += 1;
        }
        let line: Vec<char> = chars[start..end].iter().map(|ch| ch.c).collect();
        let predicted = arabic_diacritizer::predict(&line);
        for (k, p) in predicted.into_iter().enumerate() {
            let at = start + k;
            if !is_letter(chars[at].c) || has_vowel_mark(&chars[at].marks) {
                continue;
            }
            // a bare و or ي after the writer's own damma or kasra is a long vowel: voweled text
            // leaves it bare (أُغَنِّي), and the model must not make it a consonant
            if at > start && !chars[at - 1].predicted {
                let before = &chars[at - 1].marks;
                if (chars[at].c == '\u{64A}' && before.contains(KASRA)) || (chars[at].c == '\u{648}' && before.contains(DAMMA)) {
                    continue;
                }
            }
            let ch = &mut chars[at];
            // the writer's shadda stays; the model adds the vowel
            let had_shadda = ch.marks.contains(SHADDA);
            let mut m = p.to_string();
            if had_shadda && !m.contains(SHADDA) {
                m.insert(0, SHADDA);
            }
            if m != ch.marks {
                ch.predicted = true;
            }
            ch.marks = m;
        }
        start = end + 1;
    }
    no_shadda_after_sukun(chars);
}

/// A doubled consonant can't follow a consonant with no vowel (CVC + CC): where the model wrote one
/// (تَسْكُّنُ), its shadda goes; before a sun letter it is the article's lam whose sukun goes instead.
fn no_shadda_after_sukun(chars: &mut [Ch]) {
    for i in 1..chars.len() {
        if !chars[i].predicted || !chars[i].marks.contains(SHADDA) || !chars[i - 1].marks.contains(SUKUN) {
            continue;
        }
        let article_lam = chars[i - 1].c == '\u{644}' && i >= 2 && matches!(chars[i - 2].c, '\u{627}' | '\u{671}');
        if article_lam && sun(chars[i].c) {
            if chars[i - 1].predicted {
                chars[i - 1].marks = chars[i - 1].marks.replace(SUKUN, "");
            }
        } else {
            chars[i].marks = chars[i].marks.replace(SHADDA, "");
        }
    }
}

/// Two consonants with no vowel between them can't meet across words: a word ending in sukun before
/// a hamzat al-wasl (the article, اِسم, اِبن…) takes a helping vowel, kasra (قُمِ اللَّيْلَ), fatha after
/// مِن (مِنَ الْبَيْتِ), damma after a plural -um (عَلَيْكُمُ السَّلَامُ). The wasl itself then falls
/// silent, as it does after any vowel.
fn helping_vowels(chars: &mut [Ch]) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if !is_letter(chars[i].c) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_letter(chars[i].c) {
            i += 1;
        }
        let last = i - 1;
        // the next word, past spaces only (punctuation parts the phrase)
        let mut j = i;
        while j < n && chars[j].c == ' ' {
            j += 1;
        }
        let wasl_next = j > i && j + 1 < n && matches!(chars[j].c, '\u{627}' | '\u{671}') && !has_vowel_mark(&chars[j].marks) && is_letter(chars[j + 1].c);
        let c = chars[last].c;
        let closed = !has_vowel_mark(&chars[last].marks) || chars[last].marks.contains(SUKUN);
        let consonant_end = !matches!(c, '\u{627}' | '\u{649}' | '\u{622}' | '\u{629}') && !chars[last].marks.contains(DAGGER_ALIF);
        // a final و or ي after its own short vowel is a long vowel, not a consonant
        let long_end = last > start
            && ((c == '\u{648}' && chars[last - 1].marks.contains(DAMMA)) || (c == '\u{64A}' && chars[last - 1].marks.contains(KASRA)));
        if wasl_next && closed && consonant_end && !long_end && last > start {
            let skeleton: String = chars[start..=last].iter().map(|ch| ch.c).collect();
            let vowel = if skeleton == "من" {
                FATHA
            } else if c == '\u{645}' && chars[last - 1].marks.contains(DAMMA) && matches!(chars[last - 1].c, '\u{643}' | '\u{647}' | '\u{62A}') {
                DAMMA
            } else {
                KASRA
            };
            let shadda = chars[last].marks.contains(SHADDA);
            chars[last].marks = if shadda { format!("{SHADDA}{vowel}") } else { vowel.to_string() };
        }
    }
}

/// Phrase-ending punctuation (Arabic and Latin).
pub fn is_phrase_punct(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '\n' | '،' | '؛' | '؟' | '…' | '۔')
}

/// Each phrase's last word in its pausal form: no final short vowel or tanween (sukun), -an as a
/// long a, ة with no vowel (said as the a before it).
fn pausal_forms(chars: &mut [Ch], which: Pausal) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        // the end of a phrase: punctuation, or the text's end
        let mut j = i;
        while j < n && !is_phrase_punct(chars[j].c) {
            j += 1;
        }
        if let Some(last) = (i..j).rev().find(|&k| is_letter(chars[k].c)) {
            pausal_word_end(chars, last, which);
        }
        i = j + 1;
    }
}

/// A final ي or و after its own short vowel is a long vowel at a pause: a predicted shadda on it
/// (صَدِيقِيّ) would say -ijj. Clears its predicted marks; whether it did.
fn bare_final_long_vowel(chars: &mut [Ch], last: usize) -> bool {
    let c = chars[last].c;
    if (c == '\u{64A}' || c == '\u{648}') && chars[last].predicted && last > 0 {
        let short = if c == '\u{64A}' { KASRA } else { DAMMA };
        if chars[last - 1].marks.contains(short) {
            chars[last].marks.clear();
            return true;
        }
    }
    false
}

fn pausal_word_end(chars: &mut [Ch], last: usize, which: Pausal) {
    let c = chars[last].c;
    // a final alif after tanween fath: the tanween becomes a plain fatha (kitāban → kitābā)
    if c == '\u{627}' || c == '\u{649}' {
        if last > 0 && chars[last - 1].marks.contains(FATHATAN) && (which == Pausal::All || chars[last - 1].predicted) {
            chars[last - 1].marks = chars[last - 1].marks.replace(FATHATAN, &FATHA.to_string());
        }
        return;
    }
    if bare_final_long_vowel(chars, last) {
        return;
    }
    let ch = &mut chars[last];
    if which == Pausal::Predicted && !ch.predicted {
        return;
    }
    if ch.marks.contains(FATHATAN) && c != '\u{629}' && c != '\u{621}' {
        // a fathatan written without its alif (ـًى, ءً) is still -an: keep it a long a
        ch.marks = ch.marks.replace(FATHATAN, &FATHA.to_string());
        ch.marks.push(DAGGER_ALIF);
        return;
    }
    let shadda = ch.marks.contains(SHADDA);
    let vowel = has_vowel_mark(&ch.marks) && !ch.marks.contains(DAGGER_ALIF);
    if vowel || c == '\u{629}' {
        ch.marks = String::new();
        if shadda {
            ch.marks.push(SHADDA);
        }
        if c != '\u{629}' {
            ch.marks.push(SUKUN);
        }
    }
}

// ----------------------------------------------------------------------------- reading a word

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V {
    A,
    I,
    U,
}

/// One letter of a word with what its marks say.
#[derive(Clone, Debug)]
struct Unit {
    c: char,
    vowel: Option<V>,
    tanween: bool,
    shadda: bool,
    sukun: bool,
    dagger: bool,
    /// index of the letter in the word's chars
    at: usize,
}

fn units(word: &[char]) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    for (i, &c) in word.iter().enumerate() {
        if is_letter(c) {
            out.push(Unit { c, vowel: None, tanween: false, shadda: false, sukun: false, dagger: false, at: i });
            continue;
        }
        let Some(u) = out.last_mut() else { continue };
        match c {
            FATHA => u.vowel = Some(V::A),
            DAMMA => u.vowel = Some(V::U),
            KASRA => u.vowel = Some(V::I),
            FATHATAN => (u.vowel, u.tanween) = (Some(V::A), true),
            DAMMATAN => (u.vowel, u.tanween) = (Some(V::U), true),
            KASRATAN => (u.vowel, u.tanween) = (Some(V::I), true),
            SHADDA => u.shadda = true,
            SUKUN => u.sukun = true,
            DAGGER_ALIF => u.dagger = true,
            _ => {}
        }
    }
    out
}

/// The sun letters: the article's lam is said as them (ash-shams).
fn sun(c: char) -> bool {
    "تثدذرزسشصضطظلن".contains(c)
}

/// A letter's consonant.
fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'ء' | 'أ' | 'إ' | 'ؤ' | 'ئ' | 'آ' => "ʔ",
        'ب' => "b",
        'ت' | 'ة' => "t",
        'ث' => "θ",
        'ج' => "dʒ",
        'ح' => "ħ",
        'خ' => "x",
        'د' => "d",
        'ذ' => "ð",
        // a trill: as a tap [ɾ] the recogniser heard it as d or t (خير as خيد, شكرا as شكتا)
        'ر' => "r",
        'ز' => "z",
        'س' => "s",
        'ش' => "ʃ",
        'ص' => "sˤ",
        'ض' => "dˤ",
        'ط' => "tˤ",
        'ظ' => "ðˤ",
        'ع' => "ʕ̞",
        'غ' => "ʁ",
        'ف' => "f",
        'ق' => "q",
        'ك' => "k",
        'ل' => "l̪",
        'م' => "m",
        'ن' => "n",
        'ه' => "h",
        'و' => "w",
        'ي' | 'ى' => "j",
        _ => return None,
    })
}

/// Consonants that darken an a beside them to [ɑ] (tafkhim).
fn emphatic(ipa: &str) -> bool {
    matches!(ipa, "tˤ" | "dˤ" | "sˤ" | "ðˤ" | "q" | "χ" | "x" | "ʁ" | "ɫ")
}
fn pharyngealised(ipa: &str) -> bool {
    matches!(ipa, "tˤ" | "dˤ" | "sˤ" | "ðˤ")
}

/// A sound of a word and the letter it comes from.
#[derive(Clone, Debug)]
struct Phone {
    ipa: &'static str,
    long: bool,
    at: usize,
}

impl Phone {
    fn c(ipa: &'static str, at: usize) -> Phone {
        Phone { ipa, long: false, at }
    }
}

fn vowel_ipa(v: V) -> &'static str {
    match v {
        V::A => "a",
        V::I => "i",
        V::U => "u",
    }
}

fn is_vowel_ipa(ipa: &str) -> bool {
    matches!(ipa, "a" | "i" | "u" | "ɑ" | "ɑ̠" | "ɪ")
}

/// Where the word stands in its phrase.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// the word before it (in the phrase) ends in a vowel: a hamzat al-wasl is silent
    pub after_vowel: bool,
}

/// The article al- (or li-l-, bi-l-, wa-l-, fa-l-, ka-l-): where its lam is, when the word has one.
fn article_lam(u: &[Unit]) -> Option<usize> {
    let c = |k: usize| u.get(k).map(|x| x.c);
    if u.len() < 3 {
        return None;
    }
    // the article's lam carries no vowel (وَالِد is wālid); with a shadda it has merged with the
    // word's own lam (الَّذِي, allaḏī)
    let bare = |k: usize| u[k].vowel.is_none() || u[k].shadda;
    // al-
    if matches!(c(0), Some('ا' | 'ٱ')) && c(1) == Some('ل') && bare(1) {
        return Some(1);
    }
    // wa-, fa-, bi-, ka- + al-
    if matches!(c(0), Some('و' | 'ف' | 'ب' | 'ك')) && matches!(c(1), Some('ا' | 'ٱ')) && c(2) == Some('ل') && u.len() > 3 && bare(2) {
        return Some(2);
    }
    // li-l-: the alif is dropped in writing
    if c(0) == Some('ل') && c(1) == Some('ل') && !u[1].shadda && u[1].vowel.is_none() {
        return Some(1);
    }
    None
}

/// One prepared word (letters with their marks) → its sounds.
fn phones(word: &[char], ctx: Context) -> Vec<Phone> {
    let u = units(word);
    let n = u.len();
    let mut out: Vec<Phone> = Vec::new();
    let art = article_lam(&u);
    // the lam of الله: dark after a or u, and its alif long
    let allah = {
        let skel: String = u.iter().map(|x| x.c).collect();
        skel.ends_with("لله") && (skel == "الله" || skel == "لله" || skel == "بالله" || skel == "والله" || skel == "فالله" || skel == "تالله")
    };
    let mut k = 0;
    while k < n {
        let x = &u[k];
        let at = x.at;
        let prev_vowel = out.last().filter(|p| is_vowel_ipa(p.ipa)).map(|p| p.ipa);
        match x.c {
            // alif: hamzat al-wasl at the start, else a long a (or silent)
            'ا' | 'ٱ' => {
                if k == 0 || (art == Some(2) && k == 1) {
                    if k == 1 {
                        // wa-l-, bi-l-: the article's alif is silent inside the word
                        k += 1;
                        continue;
                    }
                    if let Some(v) = x.vowel {
                        // an alif carrying a vowel is a hamza typed without its seat
                        out.push(Phone::c("ʔ", at));
                        out.push(Phone::c(vowel_ipa(v), at));
                    } else if !ctx.after_vowel {
                        // a hamzat al-wasl said at a phrase's start (or after a consonant): ʔa for
                        // the article, ʔu when the next vowel is u (اُكتب), else ʔi
                        let v = if art == Some(1) {
                            "a"
                        } else if u.get(2).and_then(|y| y.vowel) == Some(V::U) {
                            "u"
                        } else {
                            "i"
                        };
                        out.push(Phone::c("ʔ", at));
                        out.push(Phone::c(v, at));
                    }
                    k += 1;
                    continue;
                }
                // the old spelling of مئة, in its compounds too (ثلاثمائة, مائتان): silent
                if k > 0 && u[k - 1].c == 'م' && u.get(k + 1).is_some_and(|y| y.c == 'ئ') && x.vowel.is_none() {
                    k += 1;
                    continue;
                }
                // after the plural wāw at the word's end (كتبوا): silent
                if k + 1 == n && k > 0 && u[k - 1].c == 'و' && u[k - 1].vowel.is_none() {
                    k += 1;
                    continue;
                }
                // after tanween fath (كتابًا): the -an is said, the alif silent
                if k > 0 && u[k - 1].tanween {
                    k += 1;
                    continue;
                }
                lengthen(&mut out, "a", at);
                k += 1;
                continue;
            }
            'ى' => {
                if x.vowel.is_none() || x.dagger {
                    // alif maqsura: a long a (or i after a kasra, as some spellers write في as فى)
                    let v = if prev_vowel == Some("i") { "i" } else { "a" };
                    lengthen(&mut out, v, at);
                    if x.tanween {
                        out.push(Phone::c("n", at));
                    }
                    k += 1;
                    continue;
                }
            }
            'آ' => {
                out.push(Phone::c("ʔ", at));
                out.push(Phone { ipa: "a", long: true, at });
                k += 1;
                continue;
            }
            'و' | 'ي' if x.vowel.is_none() && !x.shadda && k > 0 => {
                // a long vowel after its short one, or a diphthong's glide after a
                let (short, long) = if x.c == 'و' { ("u", "u") } else { ("i", "i") };
                if prev_vowel == Some(short) {
                    lengthen(&mut out, long, at);
                    k += 1;
                    continue;
                }
                if prev_vowel.is_none() && !x.sukun && out.last().is_some_and(|p| !is_vowel_ipa(p.ipa)) && k + 1 < n {
                    // a consonant with no vowel before و/ي (the model left it out): a long vowel
                    out.push(Phone { ipa: long, long: true, at });
                    k += 1;
                    continue;
                }
                // else a consonant (aw, aj, or w/j with no vowel at the end)
            }
            'ة' => {
                // ta marbuta: t with a vowel after it, silent at a pause
                match x.vowel {
                    Some(v) => {
                        out.push(Phone::c("t", at));
                        out.push(Phone::c(vowel_ipa(v), at));
                        if x.tanween {
                            out.push(Phone::c("n", at));
                        }
                    }
                    None if k + 1 < n => out.push(Phone::c("t", at)),
                    None => {
                        // pausal -a: make sure the vowel before is there
                        if prev_vowel.is_none() {
                            out.push(Phone::c("a", at));
                        }
                    }
                }
                k += 1;
                continue;
            }
            _ => {}
        }
        // the article's lam
        if art == Some(k) {
            if x.shadda {
                // the article and the word's lam as one long l, with the word's vowel
                push_consonant_and_vowel(&mut out, x, true, k, &u, allah);
                k += 1;
                continue;
            }
            let next = u.get(k + 1);
            if next.is_some_and(|y| sun(y.c)) && !x.sukun {
                // silent: the sun letter after it is doubled
                k += 1;
                push_consonant_and_vowel(&mut out, &u[k], true, k, &u, allah);
                k += 1;
                continue;
            }
            out.push(Phone::c("l̪", at));
            k += 1;
            continue;
        }
        push_consonant_and_vowel(&mut out, x, x.shadda, k, &u, allah);
        k += 1;
    }
    tafkhim(&mut out);
    // ه between vowels is voiced, as speakers say it ([ɦ]): the voiceless [h] there was heard as ح
    for i in 1..out.len().saturating_sub(1) {
        if out[i].ipa == "h" && is_vowel_ipa(out[i - 1].ipa) && is_vowel_ipa(out[i + 1].ipa) {
            out[i].ipa = "ɦ";
        }
    }
    out
}

/// A consonant (doubled for shadda) and the vowel its marks say.
fn push_consonant_and_vowel(out: &mut Vec<Phone>, x: &Unit, doubled: bool, k: usize, u: &[Unit], allah: bool) {
    let Some(mut cons) = consonant(x.c) else { return };
    let at = x.at;
    if allah && x.c == 'ل' && k + 2 >= u.len() && u.get(k + 1).is_some_and(|y| y.c == 'ه') {
        // the lam of الله (the second lam): dark after a or u, clear after i (bismi llāh)
        let before_i = out.iter().rev().find(|p| is_vowel_ipa(p.ipa)).is_some_and(|p| p.ipa == "i");
        if !before_i {
            cons = "ɫ";
        }
        if doubled {
            out.push(Phone::c(cons, at));
        }
        out.push(Phone::c(cons, at));
        // its alif is long whether written or not
        out.push(Phone { ipa: "a", long: true, at });
        return;
    }
    // a hamza seat with no vowel written: إ is i, أ at the start a
    let vowel = x.vowel.or(match x.c {
        'إ' => Some(V::I),
        'أ' if k == 0 => Some(V::A),
        _ => None,
    });
    if doubled {
        out.push(Phone::c(cons, at));
    }
    out.push(Phone::c(cons, at));
    if x.dagger {
        out.push(Phone { ipa: "a", long: true, at });
        return;
    }
    if let Some(v) = vowel {
        out.push(Phone::c(vowel_ipa(v), at));
        if x.tanween {
            out.push(Phone::c("n", at));
        }
    }
}

/// The vowel just said made long (an alif, wāw or yāʔ of length); a long vowel alone if no short
/// one comes before it (the model left the mark out).
fn lengthen(out: &mut Vec<Phone>, v: &'static str, at: usize) {
    match out.last_mut() {
        Some(p) if is_vowel_ipa(p.ipa) => {
            if p.ipa != v {
                p.ipa = v;
            }
            p.long = true;
        }
        _ => out.push(Phone { ipa: v, long: true, at }),
    }
}

/// a beside a pharyngealised emphatic is the back [ɑ̠], beside q, χ, ʁ, r or a dark l [ɑ]; a short i
/// beside a pharyngealised consonant is [ɪ].
fn tafkhim(out: &mut [Phone]) {
    let n = out.len();
    for i in 0..n {
        let ipa = out[i].ipa;
        if ipa != "a" && ipa != "i" {
            continue;
        }
        let near = |f: fn(&str) -> bool| (i > 0 && f(out[i - 1].ipa)) || (i + 1 < n && f(out[i + 1].ipa)) || (i + 2 < n && !is_vowel_ipa(out[i + 1].ipa) && f(out[i + 2].ipa) && out[i + 1].ipa == out[i + 2].ipa);
        if ipa == "a" && near(pharyngealised) {
            // the emphatics pull it furthest back: Finnish's back [ɑ̠] (F2 about 1190 Hz, male)
            out[i].ipa = "ɑ̠";
        } else if ipa == "a" && (near(emphatic) || near(|s| s == "r")) {
            out[i].ipa = "ɑ";
        } else if ipa == "i" && !out[i].long && near(pharyngealised) {
            out[i].ipa = "ɪ";
        }
    }
}

/// Klatt inherent and minimum durations (ms) for Arabic's short and long vowels: the shared table's
/// are English's stressed vowels, too long for a short vowel and too short for a long one.
fn vowel_ms(ipa: &str, long: bool) -> [f64; 2] {
    match (ipa, long) {
        ("a" | "ɑ" | "ɑ̠", false) => [125.0, 55.0],
        ("i" | "ɪ", false) => [100.0, 45.0],
        ("u", false) => [105.0, 45.0],
        ("a" | "ɑ" | "ɑ̠", true) => [265.0, 130.0],
        (_, true) => [240.0, 115.0],
        _ => [110.0, 50.0],
    }
}

/// MSA stress: a final superheavy syllable (CVVC, CVCC), else a heavy penult (CVV, CVC), else the
/// antepenult (or the first of two). Returns the index (into `ph`) of the stressed vowel.
fn stressed_vowel(ph: &[Phone]) -> Option<usize> {
    let vs: Vec<usize> = (0..ph.len()).filter(|&i| is_vowel_ipa(ph[i].ipa)).collect();
    if vs.is_empty() {
        return None;
    }
    // codas: consonants after a vowel before the next onset (the last consonant before a vowel)
    let coda_len = |k: usize| -> usize {
        let v = vs[k];
        let end = vs.get(k + 1).map_or(ph.len(), |&nx| nx - 1);
        end.saturating_sub(v + 1)
    };
    let heavy = |k: usize| ph[vs[k]].long || coda_len(k) >= 1;
    let last = vs.len() - 1;
    let superheavy = (ph[vs[last]].long && coda_len(last) >= 1) || coda_len(last) >= 2;
    let k = if superheavy || vs.len() == 1 {
        last
    } else if heavy(last - 1) || vs.len() == 2 {
        last - 1
    } else {
        last - 2
    };
    Some(vs[k])
}

/// How much longer every Arabic sound is said than the duration rules give it: a careful reading
/// pace (about 3.8 syllables a second, where the rules gave 5.3). The recogniser's word errors on
/// 20 MSA sentences: 43% at the rules' pace, 36% at 1.25, 25.8% at 1.4 (with the longer ر and
/// interdentals below; Whisper medium). The Rate slider still speeds it up.
pub const PACE: f64 = 1.4;

/// How much longer a consonant is held in speech than the rest: the trill needs time for its
/// taps to be heard (else ر is heard as ل), and the interdentals for their weak friction (else ذ is
/// heard as ت): 28.1% → 25.8% word errors with the slower pace, held-out 38.4% → 33.7%. Longer
/// closures on د and ض then gave 23.6% and 32.6% (ض itself is still the weakest letter: its release
/// is heard as ر). In song the same lengths changed nothing (sung word errors 47.2% → 49.4%,
/// character errors 28.2% → 27.0%), so song keeps one length for every consonant.
fn extra_length(ipa: &str) -> f64 {
    match ipa {
        "r" => 1.4,
        "ð" | "θ" | "ðˤ" => 1.3,
        "dˤ" => 1.4,
        "d" => 1.2,
        _ => 1.0,
    }
}

/// A prepared word → segments for speech: a doubled consonant is one long consonant, each vowel
/// carries Arabic lengths and the word's stress.
pub fn word_segments(word: &str, ctx: Context) -> Vec<Segment> {
    let cs: Vec<char> = word.chars().collect();
    let ph = phones(&cs, ctx);
    let stress = stressed_vowel(&ph);
    let mut out: Vec<Segment> = Vec::new();
    let mut i = 0;
    while i < ph.len() {
        let p = &ph[i];
        if is_vowel_ipa(p.ipa) {
            out.push(Segment { stress: Some(u8::from(stress == Some(i))), inherent_ms: Some(vowel_ms(p.ipa, p.long)), length: Some(PACE), ..Segment::new(p.ipa) });
            i += 1;
            continue;
        }
        let doubled = ph.get(i + 1).is_some_and(|q| q.ipa == p.ipa);
        let mut seg = Segment { length: Some(PACE), ..Segment::new(p.ipa) };
        if doubled {
            seg.length = Some(1.8 * PACE);
            i += 1;
        }
        let extra = extra_length(p.ipa);
        seg.length = seg.length.map(|l| l * extra);
        // Arabic's plain voiceless stops are aspirated (t, k: as in English); its emphatic ṭ and q
        // are not
        if matches!(p.ipa, "tˤ" | "q") {
            seg.aspirated = Some(false);
        } else if matches!(p.ipa, "t" | "k") {
            seg.aspirated = Some(true);
        }
        out.push(seg);
        i += 1;
    }
    out
}

fn ends_in_vowel(word: &str) -> bool {
    let cs: Vec<char> = word.chars().collect();
    phones(&cs, Context::default()).last().is_some_and(|p| is_vowel_ipa(p.ipa))
}

// ----------------------------------------------------------------------------- singing

/// A sung consonant's length, against its spoken one (the planner's default, 0.8, left n, d and r
/// so short that the recogniser heard them as l: شكرا as شوكلا). On 20 sentences sung a syllable a
/// note at 0.3 s, Whisper medium's word errors went 63.5% → 47.2% (at 1.1: 50.0%, at 1.4: 47.2%
/// with more character errors).
const SUNG_CONSONANT: f64 = 1.25;

/// Arabic syllables start with one consonant (CV, CVV, CVC, CVVC, CVCC): a doubled consonant
/// closes one note and opens the next (mu-ħam-mad).
fn is_onset(cluster: &[Segment]) -> bool {
    cluster.len() == 1
}

/// One prepared word → its sung syllables, each with its letters (and their marks) as its text.
fn sung(word: &str, ctx: Context) -> Vec<Syllable> {
    let cs: Vec<char> = word.chars().collect();
    let ph = phones(&cs, ctx);
    let segs: Vec<Segment> = ph
        .iter()
        .map(|p| {
            let mut s = Segment::new(p.ipa);
            if !is_vowel_ipa(p.ipa) {
                s.dur = super::inventory::phoneme(p.ipa, crate::anatomy::human::BodyMix::MALE).map(|d| d.dur * SUNG_CONSONANT);
            }
            s
        })
        .collect();
    let parts = syllabify_with(&segs, is_onset);
    // each syllable's first sound's letter starts its text
    let mut starts: Vec<usize> = Vec::new();
    let mut idx = 0;
    for s in &parts {
        starts.push(ph.get(idx).map_or(cs.len(), |p| p.at));
        idx += s.onset.len() + 1 + s.coda.len();
    }
    let mut out = Vec::new();
    for (k, s) in parts.into_iter().enumerate() {
        let a = if k == 0 { 0 } else { starts[k] };
        let b = if k + 1 < starts.len() { starts[k + 1] } else { cs.len() };
        let text: String = if b > a { cs[a..b].iter().collect() } else { "~".into() };
        out.push(Syllable { text, onset: s.onset, nucleus: s.nucleus, coda: s.coda, ..Default::default() });
    }
    out
}

/// The Arabic front end for sung lyrics: Arabic-script words, read as [`prepare`]d (the lyrics are
/// prepared, marks filled in, before they reach the router: `syllables::lyrics_in`).
pub struct Arabic;

impl FrontEnd for Arabic {
    fn starts(&self, c: char) -> bool {
        is_letter(c)
    }
    fn continues(&self, c: char) -> bool {
        is_letter(c) || is_mark(c) || c == TATWEEL || c == '-'
    }
    fn word(&self, word: &str) -> Vec<Syllable> {
        self.word_after(word, None)
    }
    fn word_after(&self, tok: &str, prev: Option<&str>) -> Vec<Syllable> {
        // typed hyphens split syllables explicitly; each part is read alone
        let mut after_vowel = prev.is_some_and(ends_in_vowel);
        let mut out = Vec::new();
        for part in tok.split('-').filter(|p| !p.is_empty()) {
            out.extend(sung(part, Context { after_vowel }));
            after_vowel = ends_in_vowel(part);
        }
        out
    }
}

/// Where a hamzat al-wasl fell silent after a vowel (fī š-šams, wa l-kitāb), the word starts with two
/// consonants: the first closes the note before, as it is said (fiš-šams), when that note is an
/// Arabic word's in the same phrase.
pub fn link_wasl(syls: &mut [Syllable]) {
    // a phrase's first note starting on a hamza starts on the vowel, as speech does (see `phrase`)
    for i in 0..syls.len() {
        let first = i == 0 || syls[i - 1].phrase_end;
        if first && syls[i].text.chars().any(is_letter) && syls[i].onset.len() == 1 && syls[i].onset[0].ipa == "ʔ" {
            syls[i].onset.clear();
        }
    }
    for i in 1..syls.len() {
        if syls[i].onset.len() < 2 || !syls[i].text.chars().any(is_letter) {
            continue;
        }
        let prev = &syls[i - 1];
        if prev.phrase_end || prev.melisma == Some(true) || !prev.coda.is_empty() || !prev.text.chars().any(is_letter) {
            continue;
        }
        let k = syls[i].onset.len() - 1;
        let moved: Vec<Segment> = syls[i].onset.drain(..k).collect();
        syls[i - 1].coda.extend(moved);
    }
}

// ----------------------------------------------------------------------------- speech

/// Arabic-Indic and Persian digits as ASCII.
fn ascii_digit(c: char) -> Option<char> {
    match c {
        '٠'..='٩' => char::from_digit(c as u32 - '٠' as u32, 10),
        '۰'..='۹' => char::from_digit(c as u32 - '۰' as u32, 10),
        _ => None,
    }
}

/// Text → phrases of speech segments. Arabic words and numbers are read here; Latin words go to
/// `other`, the chip's reader, which returns their segments and words.
pub fn to_phrases(text: &str, other: impl Fn(&str) -> (Vec<Segment>, Vec<String>)) -> Vec<Phrase> {
    let text: String = text.chars().map(|c| ascii_digit(c).unwrap_or(c)).collect();
    let text = expand_numbers(&text);
    let prepared = prepare(&text, Pausal::All);
    let cs: Vec<char> = prepared.chars().collect();
    let mut phrases = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let mut j = i;
        while j < cs.len() && !is_phrase_punct(cs[j]) {
            j += 1;
        }
        let mut d = j;
        while d < cs.len() && is_phrase_punct(cs[d]) {
            d += 1;
        }
        let part: String = cs[i..j].iter().collect();
        let delim: String = cs[j..d].iter().collect();
        if let Some((segments, words)) = phrase(&part, &other) {
            let question = delim.contains(['؟', '?']);
            let pause = if delim.is_empty() || delim.contains(['.', '!', '?', '؟', '\n', '…', '۔']) { 0.35 } else { 0.18 };
            phrases.push(Phrase { segments, intonation: if question { Intonation::Question } else { Intonation::Statement }, pause, words });
        }
        i = d.max(i + 1);
    }
    phrases
}

/// One phrase's prepared text → its segments and words.
fn phrase(text: &str, other: &impl Fn(&str) -> (Vec<Segment>, Vec<String>)) -> Option<(Vec<Segment>, Vec<String>)> {
    let cs: Vec<char> = text.chars().collect();
    let mut segments: Vec<Segment> = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut after_vowel = false;
    let mut i = 0;
    let mut run = String::new();
    let flush = |run: &mut String, segments: &mut Vec<Segment>, words: &mut Vec<String>| {
        if run.trim().is_empty() {
            run.clear();
            return false;
        }
        let (segs, said) = other(run);
        run.clear();
        let any = !segs.is_empty();
        segments.extend(segs);
        words.extend(said);
        any
    };
    while i < cs.len() {
        if is_letter(cs[i]) {
            if flush(&mut run, &mut segments, &mut words) {
                after_vowel = false;
            }
            let mut j = i;
            while j < cs.len() && (is_letter(cs[j]) || is_mark(cs[j])) {
                j += 1;
            }
            let w: String = cs[i..j].iter().collect();
            let mut segs = word_segments(&w, Context { after_vowel });
            if let Some(last) = segs.last_mut() {
                last.word_end = Some(true);
                after_vowel = is_vowel_ipa(&last.ipa);
                segments.append(&mut segs);
                words.push(w.chars().filter(|c| is_letter(*c)).collect());
            }
            i = j;
        } else {
            if !cs[i].is_whitespace() || !run.is_empty() {
                run.push(cs[i]);
            }
            i += 1;
        }
    }
    flush(&mut run, &mut segments, &mut words);
    // a phrase-initial hamza is the voice's own soft start: a glottal stop from silence was heard
    // as a b or w before the word (أَشْرَبُ as بأشرب)
    if segments.first().is_some_and(|s| s.ipa == "ʔ") {
        segments.remove(0);
    }
    (!segments.is_empty()).then_some((segments, words))
}

// ----------------------------------------------------------------------------- numbers

const ONES: [&str; 10] = ["صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"];
const TEENS: [&str; 10] = ["عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"];
const TENS: [&str; 10] = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"];
// spelled without the old silent alif (مائة), which would be read as a long a
const HUNDREDS: [&str; 10] = ["", "مئة", "مئتان", "ثلاثمئة", "أربعمئة", "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة"];

fn below_thousand(n: u64) -> Vec<String> {
    let (h, rest) = ((n / 100) as usize, n % 100);
    let mut parts: Vec<String> = Vec::new();
    if h > 0 {
        parts.push(HUNDREDS[h].into());
    }
    if rest > 0 || n == 0 {
        let (t, o) = ((rest / 10) as usize, (rest % 10) as usize);
        parts.push(match rest {
            0..=9 => ONES[o].into(),
            10..=19 => TEENS[o].into(),
            _ if o == 0 => TENS[t].into(),
            _ => format!("{} و{}", ONES[o], TENS[t]),
        });
    }
    parts
}

/// Digits → Arabic number words (nominative, masculine; digit by digit past a billion).
fn number_words(digits: &str) -> String {
    let d = digits.trim_start_matches('0');
    if d.is_empty() {
        return ONES[0].into();
    }
    if d.len() > 12 {
        return d.chars().filter_map(|c| c.to_digit(10)).map(|k| ONES[k as usize]).collect::<Vec<_>>().join(" ");
    }
    let n: u64 = d.parse().unwrap_or(0);
    let scales: [(u64, &str, &str, &str); 3] = [(1_000_000_000, "مليار", "ملياران", "مليارات"), (1_000_000, "مليون", "مليونان", "ملايين"), (1_000, "ألف", "ألفان", "آلاف")];
    let mut parts: Vec<String> = Vec::new();
    let mut rest = n;
    for (scale, one, two, few) in scales {
        let k = rest / scale;
        rest %= scale;
        match k {
            0 => {}
            1 => parts.push(one.into()),
            2 => parts.push(two.into()),
            3..=10 => {
                parts.extend(below_thousand(k));
                parts.push(few.into());
            }
            _ => {
                parts.extend(below_thousand(k));
                parts.push(one.into());
            }
        }
    }
    if rest > 0 {
        parts.extend(below_thousand(rest));
    }
    parts.join(" و")
}

/// Numbers in the text written out in Arabic words.
fn expand_numbers(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        // a number on its own; digits in a Latin word (MP3) are the Latin reader's
        if cs[i].is_ascii_digit() && !(i > 0 && cs[i - 1].is_ascii_alphabetic()) {
            let mut j = i;
            while j < cs.len() && cs[j].is_ascii_digit() {
                j += 1;
            }
            if j < cs.len() && cs[j].is_ascii_alphabetic() {
                while j < cs.len() && cs[j].is_ascii_alphanumeric() {
                    j += 1;
                }
                out.extend(&cs[i..j]);
                i = j;
                continue;
            }
            let digits: String = cs[i..j].iter().collect();
            out.push(' ');
            out.push_str(&number_words(&digits));
            // a decimal point (2.5, ٢٫٥): "two point five", one phrase
            if j + 1 < cs.len() && matches!(cs[j], '.' | '\u{66B}') && cs[j + 1].is_ascii_digit() {
                let mut k = j + 1;
                while k < cs.len() && cs[k].is_ascii_digit() {
                    k += 1;
                }
                let frac: String = cs[j + 1..k].iter().collect();
                out.push_str(" فاصلة ");
                out.push_str(&number_words(&frac));
                j = k;
            }
            out.push(' ');
            i = j;
        } else {
            out.push(cs[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ipa(word: &str) -> String {
        let cs: Vec<char> = word.chars().collect();
        phones(&cs, Context::default()).iter().map(|p| if p.long { format!("{}ː", p.ipa) } else { p.ipa.to_string() }).collect()
    }

    #[test]
    fn reads_full_tashkeel() {
        assert_eq!(ipa("كَتَبَ"), "kataba");
        assert_eq!(ipa("كِتَابٌ"), "kitaːbun");
        assert_eq!(ipa("مُحَمَّدٌ"), "muħammadun");
        assert_eq!(ipa("يَقُولُونَ"), "jɑquːl̪uːna");
        assert_eq!(ipa("بَيْتٌ"), "bajtun");
        assert_eq!(ipa("يَوْمٌ"), "jawmun");
    }

    #[test]
    fn the_article_and_sun_letters() {
        assert_eq!(ipa("الْقَمَرُ"), "ʔal̪qɑmɑru");
        assert_eq!(ipa("الشَّمْسُ"), "ʔaʃʃamsu");
        let cs: Vec<char> = "الشَّمْسُ".chars().collect();
        let after: String = phones(&cs, Context { after_vowel: true }).iter().map(|p| p.ipa).collect();
        assert_eq!(after, "ʃʃamsu");
        assert_eq!(ipa("وَالْكِتَابُ"), "wal̪kitaːbu");
    }

    #[test]
    fn emphatics_darken_a() {
        assert_eq!(ipa("صَبَاحٌ"), "sˤɑ̠baːħun");
        assert_eq!(ipa("طَالِبٌ"), "tˤɑ̠ːl̪ibun");
    }

    #[test]
    fn pausal_forms() {
        assert_eq!(prepare("كِتَابٌ", Pausal::All), "كِتَابْ");
        assert_eq!(prepare("كِتَابًا", Pausal::All), "كِتَابَا");
        assert_eq!(prepare("مَدْرَسَةٌ", Pausal::All), "مَدْرَسَة");
        assert_eq!(ipa("مَدْرَسَة"), "madrɑsa");
        // a typed final vowel is sung
        assert_eq!(prepare("كِتَابٌ", Pausal::Predicted), "كِتَابٌ");
    }

    #[test]
    fn listed_words_get_their_long_vowels() {
        assert_eq!(ipa(&prepare("هٰذَا", Pausal::None)), "haːðaː");
        assert_eq!(ipa(&written_out("الله")), "ʔɑɫɫɑːh");
    }

    #[test]
    fn stress() {
        let s = |w: &str| {
            let cs: Vec<char> = w.chars().collect();
            let ph = phones(&cs, Context::default());
            let k = stressed_vowel(&ph).unwrap();
            ph[..=k].iter().filter(|p| is_vowel_ipa(p.ipa)).count()
        };
        assert_eq!(s("كَتَبَ"), 1); // KA-ta-ba
        assert_eq!(s("كِتَابْ"), 2); // ki-TAAB
        assert_eq!(s("مَدْرَسَة"), 1); // MAD-ra-sa
        assert_eq!(s("مُعَلِّمْ"), 2); // mu-ʕAL-lim
    }

    #[test]
    fn sung_syllables_split_geminates() {
        let syl = Arabic.word("مُحَمَّدْ");
        let ipa: Vec<String> = syl.iter().map(|s| format!("{}{}{}", s.onset.iter().map(|x| x.ipa.as_str()).collect::<String>(), s.nucleus.ipa, s.coda.iter().map(|x| x.ipa.as_str()).collect::<String>())).collect();
        assert_eq!(ipa, ["mu", "ħam", "mad"]);
        let text: String = syl.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, "مُحَمَّدْ");
    }

    #[test]
    fn numbers() {
        assert_eq!(number_words("21"), "واحد وعشرون");
        assert_eq!(number_words("2025"), "ألفان وخمسة وعشرون");
    }
}
