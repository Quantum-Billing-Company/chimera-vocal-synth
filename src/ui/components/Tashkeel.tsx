import { arTashkeel } from "../../wasm/engine.ts";
import { ar } from "../speech.ts";
import { Chip } from "./Screen.tsx";

/** Vowel marks (tashkeel): fills the marks into Arabic text, where the writer can see and fix them
 *  before the voice reads it (the voice fills the same marks itself when they're left out). Shown
 *  only while the box holds Arabic; the first press may wait for the diacritizer to load. */
export function Tashkeel(props: { text: string; onFill: (text: string) => void }) {
  const fill = async () => {
    await ar.load().catch(() => {});
    if (ar.loaded) props.onFill(arTashkeel(props.text));
  };
  return (
    <Chip toggle={false} onClick={() => void fill()} title="Fill in the Arabic vowel marks (tashkeel), to check and fix them">
      Vowel marks
    </Chip>
  );
}
