//! Arabic diacritization: the short-vowel marks (tashkeel) a plain Arabic text leaves out,
//! predicted letter by letter by a small character model (a two-layer bidirectional LSTM, about
//! 330 thousand weights stored as 8-bit integers in `arabic_diacritizer.bin`).
//!
//! The model, its training data, recipe and checkpoints are in `tools/arabic-diacritizer/`
//! (`RECIPE.md`); `export.py` writes the file this reads. It runs off the audio thread, when a text
//! is read, like the rest of the front ends.

use crate::math;
use std::sync::LazyLock;

const FATHA: &str = "\u{64E}";
const DAMMA: &str = "\u{64F}";
const KASRA: &str = "\u{650}";
const SUKUN: &str = "\u{652}";
const FATHATAN: &str = "\u{64B}";
const DAMMATAN: &str = "\u{64C}";
const KASRATAN: &str = "\u{64D}";

/// The model's classes, in `tools/arabic-diacritizer/common.py`'s order.
const CLASSES: [&str; 15] = [
    "",
    FATHA,
    DAMMA,
    KASRA,
    SUKUN,
    FATHATAN,
    DAMMATAN,
    KASRATAN,
    "\u{651}",
    "\u{651}\u{64E}",
    "\u{651}\u{64F}",
    "\u{651}\u{650}",
    "\u{651}\u{64B}",
    "\u{651}\u{64C}",
    "\u{651}\u{64D}",
];

/// A character's input id, as `common.py`'s `char_id`: 0 pads, 1 is a space, 2 anything else.
fn char_id(c: char) -> usize {
    match c as u32 {
        _ if c.is_whitespace() => 1,
        0x621..=0x63A => c as usize - 0x621 + 3,
        0x641..=0x64A => c as usize - 0x641 + 3 + 26,
        0x671 => 3 + 36,
        _ => 2,
    }
}

struct Lstm {
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    bias: Vec<f32>,
    input: usize,
}

struct Model {
    emb: Vec<f32>,
    emb_dim: usize,
    hidden: usize,
    /// per layer: forward, reverse
    layers: Vec<[Lstm; 2]>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    classes: usize,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        v as usize
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let v = self.b[self.at..self.at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        self.at += 4 * n;
        v
    }
    /// A matrix stored as one f32 scale per row and its int8 values.
    fn matrix(&mut self, rows: usize, cols: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            let scale = self.f32s(1)[0];
            out.extend(self.b[self.at..self.at + cols].iter().map(|&q| q as i8 as f32 * scale));
            self.at += cols;
        }
        out
    }
}

static MODEL: LazyLock<Model> = LazyLock::new(|| {
    let mut r = Reader { b: include_bytes!("arabic_diacritizer.bin"), at: 0 };
    assert_eq!(&r.b[..4], b"ARDZ", "arabic_diacritizer.bin");
    r.at = 4;
    let (_version, n_chars, emb_dim, hidden, n_layers, classes) = (r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32());
    let emb = r.matrix(n_chars, emb_dim);
    let mut layers = Vec::new();
    for l in 0..n_layers {
        let input = if l == 0 { emb_dim } else { 2 * hidden };
        let mut dir = || Lstm { w_ih: r.matrix(4 * hidden, input), w_hh: r.matrix(4 * hidden, hidden), bias: r.f32s(4 * hidden), input };
        let f = dir();
        let b = dir();
        layers.push([f, b]);
    }
    let out_w = r.matrix(classes, 2 * hidden);
    let out_b = r.f32s(classes);
    Model { emb, emb_dim, hidden, layers, out_w, out_b, classes }
});

fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + math::exp(-(x as f64)))) as f32
}
fn tanh(x: f32) -> f32 {
    math::tanh(x as f64) as f32
}

fn dot(w: &[f32], x: &[f32]) -> f32 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

/// One direction of one layer over the sequence `xs` (each `input` long): the hidden states.
fn run(l: &Lstm, h_dim: usize, xs: &[Vec<f32>], reverse: bool) -> Vec<Vec<f32>> {
    let n = xs.len();
    let mut out = vec![Vec::new(); n];
    let (mut h, mut c) = (vec![0.0f32; h_dim], vec![0.0f32; h_dim]);
    let mut gates = vec![0.0f32; 4 * h_dim];
    for step in 0..n {
        let t = if reverse { n - 1 - step } else { step };
        for (g, gate) in gates.iter_mut().enumerate() {
            *gate = l.bias[g] + dot(&l.w_ih[g * l.input..(g + 1) * l.input], &xs[t]) + dot(&l.w_hh[g * h_dim..(g + 1) * h_dim], &h);
        }
        for j in 0..h_dim {
            // PyTorch's gate order: input, forget, cell, output
            let i = sigmoid(gates[j]);
            let f = sigmoid(gates[h_dim + j]);
            let g = tanh(gates[2 * h_dim + j]);
            let o = sigmoid(gates[3 * h_dim + j]);
            c[j] = f * c[j] + i * g;
            h[j] = o * tanh(c[j]);
        }
        out[t] = h.clone();
    }
    out
}

/// A line of bare characters (no marks) → each character's predicted marks ("" for a character
/// that isn't an Arabic letter, or a letter the model leaves bare).
pub fn predict(line: &[char]) -> Vec<&'static str> {
    if line.is_empty() {
        return Vec::new();
    }
    let m = &*MODEL;
    let mut xs: Vec<Vec<f32>> = line.iter().map(|&c| {
        let id = char_id(c);
        m.emb[id * m.emb_dim..(id + 1) * m.emb_dim].to_vec()
    }).collect();
    for [fwd, rev] in &m.layers {
        let f = run(fwd, m.hidden, &xs, false);
        let b = run(rev, m.hidden, &xs, true);
        xs = f.into_iter().zip(b).map(|(mut a, b)| {
            a.extend(b);
            a
        }).collect();
    }
    xs.iter()
        .zip(line)
        .map(|(h, &c)| {
            if char_id(c) < 3 {
                return "";
            }
            let mut best = (0, f32::NEG_INFINITY);
            for k in 0..m.classes {
                let v = m.out_b[k] + dot(&m.out_w[k * 2 * m.hidden..(k + 1) * 2 * m.hidden], h);
                if v > best.1 {
                    best = (k, v);
                }
            }
            CLASSES[best.0]
        })
        .collect()
}
