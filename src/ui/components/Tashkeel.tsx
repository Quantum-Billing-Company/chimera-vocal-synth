import { arTashkeel } from "../../wasm/engine.ts";
import { Chip } from "./Screen.tsx";

/** تشكيل: fills the vowel marks into Arabic text, where the writer can see and fix them before the
 *  voice reads it (the voice fills the same marks itself when they're left out). */
export function Tashkeel(props: { text: string; onFill: (text: string) => void }) {
  return (
    <Chip toggle={false} lang="ar" dir="rtl" onClick={() => props.onFill(arTashkeel(props.text))} title="Fill in the vowel marks (tashkeel), to check and fix them">
      تشكيل
    </Chip>
  );
}
