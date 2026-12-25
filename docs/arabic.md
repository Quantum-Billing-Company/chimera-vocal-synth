# Arabic

Speak and Sing read Arabic from its script, so nothing needs choosing: type Arabic in either box
and the Arabic front end reads it, whatever language chip is lit. **AR** in the language chips
offers Arabic examples and reads Latin words beside Arabic as English. The reading is Modern
Standard Arabic (MSA, الفصحى); no dialect yet.

A build of this branch runs at https://quantum-billing-company.github.io/public/chimera/ (copied into
the Quantum-Billing-Company/public repo's `chimera/` folder; build it with
`bun run wasm && bunx vite build --base=./ --sourcemap=false`).

`crates/chimera/src/phonetics/arabic.rs` reads the spelling;
`crates/chimera/src/phonetics/arabic_diacritizer.rs` fills in the marks a plain text leaves out.

## Writing it

- **With full tashkeel** (الحركات), a word is read exactly as written: فَتْحَة ضَمَّة كَسْرَة,
  سُكُون, شَدَّة, تَنْوِين, and the dagger alif (هٰذَا). This is the way to say a word your way.
- **Without marks**, or with some, a small model predicts the missing ones from the whole line
  (below). Marks you type are kept; the model fills only the letters that have none.
- **تشكيل**, beside the other buttons in Speak and Sing when the box holds Arabic, puts the
  model's marks into the box, so you can see them and fix any before playing. It changes no
  letter and keeps every mark you typed; reading the filled text says what reading the bare text
  did.
- A handful of words spelt without a long vowel they say (هذا, ذلك, لكن, الله, الرحمن, هؤلاء…)
  come from a short list when typed bare.
- Arabic punctuation parts phrases (، ؛ ؟), and ؟ asks a question. Numbers (Western or
  Arabic-Indic digits) are read out in Speak: ٢٠٢٥ → ألفان وخمسة وعشرون.
- In Sing a syllable is a note (CV, CVV, CVC): كِتَابْ is ki-taab, and a doubled consonant closes
  one note and opens the next (مُحَمَّد → mu-ħam-mad). `-` alone holds the previous vowel onto the
  next note; hyphens split a word your way.

## What it does

| | |
|---|---|
| Consonants | ء أ إ ؤ ئ [ʔ] (not at a phrase's start, where the voice's own soft onset says it), ث [θ], ج [dʒ], ح [ħ], خ [x], ذ [ð], ر a trill [r], ش [ʃ], ع the pharyngeal approximant [ʕ̞] (a new sound: the root drawn back, no frication), غ [ʁ], ق [q], ل a clear [l̪], ه [h], voiced [ɦ] between vowels |
| Emphatics | ص ض ط ظ are new sounds, [sˤ dˤ tˤ ðˤ]: the plain consonant with a second, pharyngeal gesture (the tongue body low and back, the root retracted). The fricatives' constrictions are calibrated like the rest (`chimera calibrate consonants`) |
| Vowels | short a i u; long aː iː uː (ا و ي ى after their short vowel); the diphthongs aw aj. In speech each has Arabic lengths (a short vowel about half a long one), and every sound is said 1.4 times as long as the duration rules give (a careful reading pace, about 3.8 syllables a second), the trill ر 1.4 times more, ث ذ ظ 1.3, د ض 1.2 and 1.4 (their closures) |
| Tafkhim | a beside an emphatic is the back [ɑ̠] (F2 1150 Hz against plain a's 1470 in the male voice, about what speakers show); beside q, χ, ʁ, r or الله's dark l it is [ɑ]; a short i beside an emphatic is [ɪ] |
| Shadda | a doubled consonant: in speech one consonant 1.8 times as long, in song split across two notes |
| The article | ال: its lam silent before a sun letter, which is doubled (الشَّمْس ash-shams); said before a moon letter (الْقَمَر al-qamar); also after و ف ب ك and as لل |
| Hamzat al-wasl | silent after a vowel (فِي الْبَيْت fi l-bayt), ʔa (the article) or ʔi / ʔu at a phrase's start. A word ending in sukun before it takes a helping vowel: i (قُمِ اللَّيْلَ), a after مِن (مِنَ الْبَيْت), u after -kum, -hum, -tum (عَلَيْكُمُ السَّلَام) |
| الله | its lam dark [ɫ] after a or u (wallāh), clear after i (billāh), its alif long |
| Ta marbuta | t with a vowel after it, silent (the a before it) at a pause |
| Tanween | -an -un -in inside a phrase; at a pause -an is a long a and the others drop (below) |
| Pausal form | in Speak the last word of every phrase loses its final short vowel or tanween (waqf). In Sing a final vowel you typed is sung; one the model predicted is dropped |
| Stress (Speak) | a final superheavy syllable (CVVC, CVCC), else a heavy penult (CVV, CVC), else the antepenult |

## The diacritizer

A two-layer bidirectional LSTM over characters, 1.24 million weights stored as 8-bit integers
(`arabic_diacritizer.bin`, 1.27 MB, built into the engine so the app, the CLI and the plugin all
have it). For each letter it picks one of 15 classes: nothing, a vowel, sukun, tanween, or shadda
with one of those. It runs when a text is read, off the audio thread.

It was trained on the cleaned Tashkeela benchmark of Fadel et al. (2019, MIT), about 2.3 million
words of mostly classical text, together with 1,269 modern sentences (FLEURS, CC BY 4.0) voweled
by CATT, a much larger open diacritizer (Abjad AI, Apache 2.0). Everything to rebuild it is in
[tools/arabic-diacritizer/](../tools/arabic-diacritizer/): the data, the scripts, the exact recipe
([RECIPE.md](../tools/arabic-diacritizer/RECIPE.md)) and the checkpoint.

| Letters given the wrong mark, case endings included | Tashkeela test | WikiNews (modern news, voweled by people) | of which case endings |
|---|---|---|---|
| first model | 3.7% | 13.7% | 22.6% |
| with the modern sentences | 3.8% | 10.2% | 20.3% |
| a wider model, trained on both from the start (as shipped) | 3.3% | 8.9% | 19.3% |
| CATT (21.6 MB, too big for the page; for comparison) | | 6.3% | 16.0% |

Case endings (إعراب) are still its commonest error, and it still leans classical (العالم as
al-ʕālim, the scholar, more readily than al-ʕālam, the world). For a word that must be right, type
its marks, or press تشكيل and fix the ones it got wrong.

## How it was checked

There is no native speaker's verdict yet (the front-end design asks for one). The renders are read
back by a speech recogniser, Whisper medium (multilingual, through faster-whisper), as the other
languages are checked by the scramble test: 20 everyday MSA sentences, typed with full tashkeel,
each in the male and the female voice, words compared without their marks.

| Speech | Word errors | Character errors |
|---|---|---|
| first version | 43.3% | 19.5% |
| a careful pace (every sound 1.25 times the rules' length) | 36.0% | 16.8% |
| + ع an approximant, خ velar [x] | 31.5% | 15.6% |
| + ه voiced between vowels, a clear ل | 30.3% | 13.7% |
| + no glottal stop at a phrase's start | 27.5% | 11.7% |
| + a slower pace (1.4), a longer trill ر and longer ث ذ ظ | 25.8% | 10.7% |
| + longer د and ض closures | 23.6% | 10.1% |
| + the less breathy voice source (folds closing with a return phase, slit-shaped aspiration; as shipped) | 27.0% | 11.3% |
| the same 20 sentences typed with no marks at all (the model fills them) | 23.0% | 9.7% |

Ten more sentences kept apart from the tuning (`heldout`) went from 38.4% to 32.6% word errors over
the pace and closure changes, and to 30.2% (11.0% character errors) with the new voice source,
which the fixed set reads as worse: the recogniser hears the two sets differently, and English stays
at 2.2%. For scale, the same recogniser gets 10.1% word errors (3.0% character
errors) on real people reading MSA (the first 20 clips of FLEURS `ar_eg` test), and 2.2% on 20
English sentences through this same voice.

| Singing (each sentence a syllable a note, 0.3 s a note) | Word errors | Character errors |
|---|---|---|
| sung consonants at the planner's default length | 63.5% | 35.5% |
| sung consonants 1.25 times their spoken length (as shipped) | 47.2% | 28.2% |

Sung, a typed tanween is sung (نورٌ as nūrun), which the recogniser writes as another word, so
singing's numbers run high. An earlier round with Whisper small on 8 sentences found the tap ر heard
as d or t (79.5% word errors; 61.5% with the trill). The same recogniser hears the English "Hello and
welcome to this beautiful world." word for word. ص is now heard right 13 times in 14; ض is the weakest letter (half its 8 heard wrong: its release
after silence is heard as ر, ضحك as رحك), then د, ذ and ف. A recogniser is a screen, not a
listener.

## Not yet

- **A native speaker's ear.** Everything above is by rule and by the recogniser.
- **Dialects.** MSA only: ج is [dʒ], ق is [q], ث ذ are interdental.
- **Case endings by the model** are wrong about one time in five on modern text; the pausal form
  hides them at a phrase's end only. تشكيل shows them so they can be fixed.
- **ض** after silence: its release is heard as ر. The fix is in the planner's voiced-stop release,
  which English shares, so it waits for a re-bless of the goldens.
- **A long vowel before hamzat al-wasl** stays long (فِي الْبَيْت is fī l-bayt, where speakers
  shorten it), and tanween before it isn't given its helping vowel.
- **No scramble-test material** in Arabic yet (`tools/asr/scramble.py` has no Arabic judge).
- **The interface** stays in English (README, Vision & scope 8); the text boxes run right to left
  when they hold Arabic.
