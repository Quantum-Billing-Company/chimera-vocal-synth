/**
 * Arabic through the page's path: the wasm calls Speak and Sing make, and the words Speak shows at
 * the mouth (docs/arabic.md).
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { initEngine } from "./harness.ts";
import { loadArabicDiacritizer } from "../src/wasm/chimera.ts";

await initEngine();
// the page fetches the diacritizer the first time it reads Arabic (ArabicDiacritizer.load); here, from disk
const modelPath = fileURLToPath(new URL("../public/data/arabic-diacritizer.bin", import.meta.url));
const { speakPhrases, lyricsToSyllables, planPhrases, hasArabic, arTashkeel } = await import("../src/wasm/engine.ts");
const { wordSpans } = await import("../src/ui/words.ts");
const male = { female: 0, child: 0 };

describe("Arabic", () => {
  test("before the diacritizer loads, plain text keeps only its own marks; a bad file is refused", () => {
    expect(arTashkeel("كتب")).toBe("كتب");
    expect(() => loadArabicDiacritizer(new Uint8Array([1, 2, 3]))).toThrow();
    loadArabicDiacritizer(new Uint8Array(readFileSync(modelPath)));
    expect(arTashkeel("كتب")).not.toBe("كتب");
  });

  test("the تشكيل button's call fills the marks and keeps the letters", () => {
    const out = arTashkeel("ذهب الولد إلى المدرسة");
    expect(out.replace(/[\u064b-\u0655\u0670]/gu, "")).toBe("ذهب الولد إلى المدرسة");
    expect(out.length).toBeGreaterThan(30);
    expect(arTashkeel("صَبَاحُ الْخَيْرِ")).toBe("صَبَاحُ الْخَيْرِ");
  });

  test("Speak reads Arabic by its script, whichever language chip is lit", () => {
    for (const lang of ["en", "tr", "es", "fi", "ar"] as const) {
      const phrases = speakPhrases("اَلسَّلَامُ عَلَيْكُمْ؟", lang);
      expect(phrases.length).toBe(1);
      // the phrase starts on its vowel (no glottal stop from silence); ع is the approximant ʕ̞, ل the clear l̪
      expect(phrases[0].segments.map((s) => s.ipa).join("")).toBe("asal̪amuʕ̞al̪ajkum");
      expect(phrases[0].intonation).toBe("question");
    }
  });

  test("plain text is read too, its marks predicted", () => {
    const segs = speakPhrases("ذهب الولد", "ar")[0].segments;
    expect(segs.filter((s) => ["a", "i", "u", "ɑ", "ɪ"].includes(s.ipa)).length).toBeGreaterThanOrEqual(4);
  });

  test("each word gets its span in the plan", () => {
    const phrases = speakPhrases("صَبَاحُ الْخَيْرِ يَا صَدِيقِي.", "ar");
    const plan = planPhrases(phrases, { body: male, t0: 0, lang: "ar" });
    const words = wordSpans(phrases, plan);
    expect(words.map((w) => w.text)).toEqual(["صباح", "الخير", "يا", "صديقي"]);
  });

  test("lyrics become Arabic syllables, a doubled consonant across two notes", () => {
    const syl = lyricsToSyllables("مُحَمَّدْ", "en");
    expect(syl.map((s) => s.onset.map((c) => c.ipa).join("") + s.nucleus.ipa + s.coda.map((c) => c.ipa).join(""))).toEqual(["mu", "ħam", "mad"]);
    expect(syl.map((s) => s.text).join("")).toBe("مُحَمَّدْ");
    expect(lyricsToSyllables("مُحَمَّدْ", "ar")).toEqual(syl);
  });

  test("the page knows Arabic text when it sees it", () => {
    expect(hasArabic("hello مرحبا")).toBe(true);
    expect(hasArabic("hello")).toBe(false);
  });
});
