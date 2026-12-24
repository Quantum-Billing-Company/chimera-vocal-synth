# Arabic

Speak and Sing read Arabic from its script, so nothing needs choosing: type Arabic in either box
and the Arabic front end reads it, whatever language chip is lit. **AR** in the language chips
offers Arabic examples and reads Latin words beside Arabic as English. The reading is Modern
Standard Arabic (MSA, الفصحى); no dialect yet.

`crates/chimera/src/phonetics/arabic.rs` reads the spelling;
`crates/chimera/src/phonetics/arabic_diacritizer.rs` fills in the marks a plain text leaves out.

## Writing it

- **With full tashkeel** (الحركات), a word is read exactly as written: فَتْحَة ضَمَّة كَسْرَة,
  سُكُون, شَدَّة, تَنْوِين, and the dagger alif (هٰذَا). This is the way to say a word your way.
- **Without marks**, or with some, a small model predicts the missing ones from the whole line
  (below). Marks you type are kept; the model fills only the letters that have none.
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
| Vowels | short a i u; long aː iː uː (ا و ي ى after their short vowel); the diphthongs aw aj. In speech each has Arabic lengths (a short vowel about half a long one), and every sound is said a quarter longer than the duration rules give: a careful reading pace, about 4.3 syllables a second |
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

A two-layer bidirectional LSTM over characters, 566 thousand weights stored as 8-bit integers
(`arabic_diacritizer.bin`, 587 KB, built into the engine so the app, the CLI and the plugin all
have it). For each letter it picks one of 15 classes: nothing, a vowel, sukun, tanween, or shadda
with one of those. It runs when a text is read, off the audio thread.

It was trained on the cleaned Tashkeela benchmark of Fadel et al. (2019, MIT), about 2.3 million
words. Everything to rebuild it is in [tools/arabic-diacritizer/](../tools/arabic-diacritizer/):
the data, the scripts, the exact recipe ([RECIPE.md](../tools/arabic-diacritizer/RECIPE.md)) and
the checkpoint. It gives 3.7% of the test split's letters the wrong mark, case endings included
(RECIPE.md has the runs).

Most of that text is classical (fiqh, hadith, grammar), so the model leans classical: it reads
العالم as al-ʕālim (the scholar) more readily than al-ʕālam (the world), and case endings
(إعراب) are its commonest error. For a word that must be right, type its marks.

## How it was checked

There is no native speaker's verdict yet (the front-end design asks for one). The renders were
read back by a speech recogniser, Whisper small (multilingual, through faster-whisper), as the
other languages are checked by the scramble test. On eight everyday MSA sentences, each rendered
in the male and the female voice, comparing words without their marks:

| | Word errors | Character errors |
|---|---|---|
| ر as a tap [ɾ] (first version) | 79.5% | 30.3% |
| ر as a trill [r], typed with full tashkeel | 61.5% | 24.3% |
| the same sentences typed plain (marks from the model) | 61.5% | 26.9% |

Some lines it hears word for word or nearly: اَلسَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللّٰهِ وَبَرَكَاتُهُ
(heard as أسلام وعليكم ورحمة الله وبركاته), شكرا جزيلا على المساعدة, and sung, أَنَا صَوْتٌ مِنْ
هَوَاءْ، أُغَنِّي لَكَ كُلَّ مَسَاءْ (heard as أنا صوت من هوا أغني لك كل مصاب). It still hears ص as س,
and the female voice less well than the male. The same recogniser hears the English "Hello and
welcome to this beautiful world." word for word. A recogniser is a screen, not a listener.

## Not yet

- **A native speaker's ear.** Everything above is by rule and by the recogniser.
- **Dialects.** MSA only: ج is [dʒ], ق is [q], ث ذ are interdental.
- **Case endings by the model** are often wrong inside a phrase; the pausal form hides them at a
  phrase's end only.
- **A long vowel before hamzat al-wasl** stays long (فِي الْبَيْت is fī l-bayt, where speakers
  shorten it), and tanween before it isn't given its helping vowel.
- **No scramble-test material** in Arabic yet (`tools/asr/scramble.py` has no Arabic judge).
- **The interface** stays in English (README, Vision & scope 8); the text boxes run right to left
  when they hold Arabic.
