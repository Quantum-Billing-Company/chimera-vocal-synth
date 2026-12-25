//! Arabic (`phonetics::arabic`): text with and without its marks, through speech, sung lyrics and
//! the planner (docs/arabic.md).
use chimera::anatomy::human::BodyMix;
use chimera::phonetics::arabic::{self, Pausal};
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::mandarin::MandarinLexicon;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::phonetics::songs::DEMO_SONGS;
use chimera::phonetics::spanish::SpanishG2P;
use chimera::phonetics::speak;
use chimera::phonetics::syllables::{Lang, lyrics_in, lyrics_to_syllables};
use chimera::phonetics::{Intonation, Segment, Syllable};

/// The diacritizer, as the page and the CLI load it (public/data/arabic-diacritizer.bin).
fn model() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../public/data/arabic-diacritizer.bin");
    chimera::phonetics::arabic_diacritizer::load(&std::fs::read(path).expect(path)).unwrap();
}

fn ipa(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.ipa.as_str()).collect::<Vec<_>>().join(" ")
}

fn phrases(text: &str, lang: Lang) -> Vec<chimera::phonetics::Phrase> {
    speak::to_phrases(text, lang, &EnglishG2P::new(), &SpanishG2P::new(), &MandarinLexicon::new())
}

fn sung(syl: &[Syllable]) -> Vec<String> {
    syl.iter().map(|s| format!("{}{}{}", s.onset.iter().map(|x| x.ipa.as_str()).collect::<String>(), s.nucleus.ipa, s.coda.iter().map(|x| x.ipa.as_str()).collect::<String>())).collect()
}

#[test]
fn speak_reads_arabic_whatever_chip_is_lit() {
    model();
    for lang in [Lang::En, Lang::Tr, Lang::Es, Lang::Fi, Lang::Ar] {
        let p = phrases("اَلسَّلَامُ عَلَيْكُمْ.", lang);
        assert_eq!(p.len(), 1, "{lang:?}");
        // the article before a sun letter: its lam silent, the s long; pausal at the phrase's end
        // the phrase starts on its vowel (no glottal stop from silence); ع is the approximant [ʕ̞]
        assert_eq!(ipa(&p[0].segments), "a s a l̪ a m u ʕ̞ a l̪ a j k u m", "{lang:?}");
        assert!((p[0].segments[1].length.unwrap() - 1.8 * chimera::phonetics::arabic::PACE).abs() < 1e-9);
        assert_eq!(p[0].words, ["السلام", "عليكم"]);
    }
}

#[test]
fn a_question_mark_asks() {
    model();
    let p = phrases("كَيْفَ حَالُكَ؟", Lang::En);
    assert_eq!(p[0].intonation, Intonation::Question);
    // and the Arabic comma parts phrases
    assert_eq!(phrases("نَعَمْ، شُكْرًا.", Lang::En).len(), 2);
}

#[test]
fn latin_words_beside_arabic_go_to_the_chip() {
    model();
    let p = phrases("أَنَا أُحِبُّ hello جِدًّا", Lang::Ar);
    assert!(p[0].words.contains(&"hello".to_string()), "{:?}", p[0].words);
    // English words carry English speech's rules, the Arabic ones don't
    assert!(p[0].segments.iter().any(|s| s.english));
    assert!(p[0].segments.iter().filter(|s| s.ipa == "ħ").all(|s| !s.english));
}

#[test]
fn plain_text_gets_its_marks_from_the_model() {
    model();
    // every Arabic letter but a long vowel's alif has a mark after preparing
    let out = arabic::prepare("ذهب الولد الى المدرسة", Pausal::None);
    let bare: Vec<char> = out.chars().filter(|c| arabic::is_letter(*c)).collect();
    assert_eq!(bare.len(), "ذهبالولدالىالمدرسة".chars().count());
    assert!(out.chars().filter(|c| arabic::is_mark(*c)).count() >= 10, "{out}");
    // the first word is the verb ذَهَبَ: its first two letters take fatha
    assert!(out.starts_with("ذَهَبَ"), "{out}");
    // a typed mark is kept: the writer's kasra on ذ stays (whatever the model would say)
    assert!(arabic::prepare("ذِهب", Pausal::None).starts_with("ذِ"));
}

#[test]
fn the_pausal_form() {
    model();
    // Speak: a phrase's last word loses its final short vowel and its tanween; -an is a long a
    assert_eq!(arabic::prepare("كِتَابٌ", Pausal::All), "كِتَابْ");
    assert_eq!(arabic::prepare("شُكْرًا", Pausal::All), "شُكْرَا");
    // Sing: a final vowel the writer typed is sung
    assert_eq!(arabic::prepare("كِتَابٌ", Pausal::Predicted), "كِتَابٌ");
}

#[test]
fn sung_syllables_are_cv_and_split_a_doubled_consonant() {
    model();
    let g = EnglishG2P::new();
    assert_eq!(sung(&lyrics_to_syllables("مُحَمَّدْ", &g)), ["mu", "ħam", "mad"]);
    assert_eq!(sung(&lyrics_to_syllables("كِتَابْ", &g)), ["ki", "taːb"].map(|s| s.replace('ː', "")));
    // the article's alif falls silent after a vowel and its lam closes the note before
    assert_eq!(sung(&lyrics_to_syllables("فِي الْبَيْتْ", &g)), ["fil̪", "bajt"]);
    // before a sun letter it is that letter, doubled across the notes
    assert_eq!(sung(&lyrics_to_syllables("فِي الشَّمْسْ", &g)), ["fiʃ", "ʃams"]);
    // each note shows its letters, the marks with them
    let texts: String = lyrics_to_syllables("فِي الشَّمْسْ", &g).iter().map(|s| s.text.as_str()).collect();
    assert_eq!(texts, "فِيالشَّمْسْ");
}

#[test]
fn every_latin_language_routes_arabic_lyrics() {
    model();
    let g = EnglishG2P::new();
    let zh = MandarinLexicon::new();
    for lang in [Lang::En, Lang::Tr, Lang::Es, Lang::Fi, Lang::Ar] {
        assert_eq!(sung(&lyrics_in("سَلَامْ", &g, &zh, lang)), ["sa", "l̪am"], "{lang:?}");
    }
}

#[test]
fn the_demo_song_has_a_note_per_syllable() {
    model();
    let g = EnglishG2P::new();
    let song = DEMO_SONGS.iter().find(|s| arabic::contains_arabic(s.lyrics)).expect("an Arabic demo song");
    assert_eq!(lyrics_to_syllables(song.lyrics, &g).len(), song.notes.len());
}

#[test]
fn emphatics_darken_the_a_and_plan() {
    model();
    let p = phrases("صَبَاحُ الْخَيْرْ", Lang::En);
    let segs = &p[0].segments;
    assert_eq!(segs[0].ipa, "sˤ");
    // the a after it is the back [ɑ̠]
    assert_eq!(segs[1].ipa, "ɑ̠");
    // and the planner voices every sound the reader writes (nothing skipped)
    let plan = plan_utterance(segs, &PlanOptions { body: BodyMix::MALE, ..Default::default() });
    let planned: Vec<&str> = plan.segments.iter().map(|s| s.ipa.as_str()).filter(|s| *s != "_").collect();
    for s in segs {
        assert!(planned.contains(&s.ipa.as_str()), "{} not planned: {planned:?}", s.ipa);
    }
}

#[test]
fn long_vowels_are_about_twice_short_ones() {
    model();
    let p = phrases("كَتَبَ كَاتِبٌ", Lang::En);
    let plan = plan_utterance(&p[0].segments, &PlanOptions { body: BodyMix::MALE, ..Default::default() });
    let vowels: Vec<f64> = plan.segments.iter().filter(|s| s.kind == "vowel").map(|s| s.t1 - s.t0).collect();
    // ka-ta-ba, then kaa-ti-b (pausal): the long aa against the short a's
    let short = vowels[1];
    let long = vowels[3];
    assert!(long > 1.6 * short, "long {long:.3} short {short:.3} ({vowels:?})");
}

#[test]
fn numbers_are_read_out() {
    model();
    let p = phrases("عِنْدِي ٣ كُتُبْ", Lang::En);
    assert!(p[0].words.iter().any(|w| w == "ثلاثة"), "{:?}", p[0].words);
}

#[test]
fn impossible_predicted_marks_are_dropped() {
    model();
    // the model once wrote تَسْكُّنُ (a doubled consonant after one with no vowel) and صَدِيقِيّْ (a
    // final ي doubled after its kasra)
    assert!(!arabic::prepare("تسكن", Pausal::None).contains("سْكّ"));
    let p = arabic::prepare("يا صديقي", Pausal::All);
    assert!(p.ends_with("قِي") || !p.contains("يّ"), "{p}");
}

#[test]
fn a_helping_vowel_before_hamzat_al_wasl() {
    model();
    // two consonants can't meet across words: min takes a, -um takes u, the rest i, and the wasl
    // then falls silent (no glottal stop)
    let said = |t: &str| ipa(&phrases(t, Lang::En)[0].segments);
    assert_eq!(said("مِنْ الْبَيْتِ هُنَا"), "m i n a l̪ b a j t i h u n a");
    assert_eq!(said("عَلَيْكُمْ السَّلَامُ يَا"), "ʕ̞ a l̪ a j k u m u s a l̪ a m u j a");
    assert_eq!(said("قُمْ اللَّيْلَ كُلَّهُ"), "q u m i l̪ a j l̪ a k u l̪ a h");
}

#[test]
fn a_bare_long_vowel_in_voweled_text_stays_long() {
    model();
    // the model had put a fatha on the ي of أُغَنِّي and sung "ni-ya"
    let g = EnglishG2P::new();
    assert_eq!(sung(&lyrics_to_syllables("أُغَنِّي لَكَ", &g)), ["u", "ʁɑn", "ni", "l̪a", "ka"]);
}

#[test]
fn sung_consonants_are_held_longer_than_the_planner_s_default() {
    model();
    // at the default (0.8 of spoken) n, d and r were heard as l
    let g = EnglishG2P::new();
    let syl = lyrics_to_syllables("شُكْرًا", &g);
    let r = syl[1].onset.iter().find(|s| s.ipa == "r").expect("r");
    assert!(r.dur.unwrap() > 0.11, "{:?}", r.dur);
}

#[test]
fn tashkeel_fills_marks_and_keeps_the_writers_letters_and_marks() {
    model();
    let strip = |s: &str| s.chars().filter(|&c| !arabic::is_mark(c)).collect::<String>();
    for text in ["ذهب الولد إلى المدرسة", "هذا بيت عمرو.", "من البيت", "كتب الطالبُ الدرسَ"] {
        let out = arabic::tashkeel(text);
        // the same letters, so the box holds what the writer typed
        assert_eq!(strip(&out), strip(text), "{text} → {out}");
        // every letter that takes a vowel has one or sukun or shadda (bare alif, ى, long و/ي aside)
        assert!(out.chars().filter(|&c| arabic::is_mark(c)).count() > strip(text).chars().filter(|c| *c != ' ').count() / 2, "{out}");
    }
    // the writer's own marks stay where they wrote them
    let out = arabic::tashkeel("كتب الطالبُ الدرسَ");
    assert!(out.contains("الطَّالِبُ") || out.contains("الطّالِبُ") || out.contains("ٱلطَّالِبُ") || out.contains("بُ "), "{out}");
    assert!(out.ends_with("سَ"), "{out}");
    // a listed word gets its marks (هذا with its dagger alif), عمرو keeps its silent و
    let out = arabic::tashkeel("هذا بيت عمرو.");
    assert!(out.starts_with("هٰذَا"), "{out}");
    assert!(strip(&out).contains("عمرو"), "{out}");
    // the helping vowel between words: مِنَ الْبَيْتِ
    assert!(arabic::tashkeel("من البيت").starts_with("مِنَ"), "{}", arabic::tashkeel("من البيت"));
    // reading the filled text says what reading the bare text did
    let bare = phrases("ذهب الولد إلى المدرسة.", Lang::Ar);
    let filled = phrases(&arabic::tashkeel("ذهب الولد إلى المدرسة."), Lang::Ar);
    assert_eq!(ipa(&bare[0].segments), ipa(&filled[0].segments));
}


#[test]
fn a_lam_with_its_own_vowel_is_not_the_article_and_one_with_shadda_is_both_lams() {
    model();
    // والد was read wadd-, and الذي/التي ʔaððiː/ʔattiː: the lam dropped before a sun letter
    for t in ["جاء والدي.", "وَالِدِي"] {
        assert!(ipa(&phrases(t, Lang::Ar)[0].segments).contains("w a l̪ i d i"), "{t}");
    }
    for (t, want) in [("الذي جاء.", "a l̪ a ð i"), ("الَّتِي", "a l̪ a t i"), ("والذي", "w a l̪ a ð i")] {
        let p = phrases(t, Lang::Ar);
        assert!(ipa(&p[0].segments).starts_with(want), "{t}: {}", ipa(&p[0].segments));
        // the lam is the long one (two lams), not the consonant after it
        let segs = &p[0].segments;
        let l = segs.iter().position(|s| s.ipa == "l̪").unwrap();
        assert!(segs[l].length.unwrap_or(1.0) > segs[l + 2].length.unwrap_or(1.0), "{t}");
    }
}

#[test]
fn hundreds_have_no_long_a_and_digits_in_latin_words_stay_latin() {
    model();
    // خمسمائة was read xamsamaːʔa: its silent alif said as a long a
    for (t, word) in [("٥٠٠", "خمسمئة"), ("٣٠٠ كتاب", "ثلاثمئة"), ("١٠٠", "مئة"), ("ثلاثمائة", "ثلاثمائة")] {
        let p = phrases(t, Lang::Ar);
        assert_eq!(p[0].words[0], word, "{t}");
        assert!(ipa(&p[0].segments).contains("m i ʔ a"), "{t}: {}", ipa(&p[0].segments));
    }
    // MP3 was MP ثلاثة, and 2.5 two phrases
    let p = phrases("شغل MP3 بسرعة 2.5", Lang::Ar);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].words, ["شغل", "mp", "three", "بسرعة", "اثنان", "فاصلة", "خمسة"]);
}

#[test]
fn vowel_marks_leave_a_phrase_s_last_long_vowel_bare() {
    model();
    for t in ["صباح الخير يا صديقي", "صباح الخير يا صديقي."] {
        let out = arabic::tashkeel(t);
        assert!(!out.contains("يّ"), "{out}");
        assert_eq!(ipa(&phrases(&out, Lang::Ar)[0].segments), ipa(&phrases(t, Lang::Ar)[0].segments), "{out}");
    }
}
