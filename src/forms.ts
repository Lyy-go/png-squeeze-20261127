// Image analysis and the lossless forms an image can be written in:
// palette (type 3), grey (0), grey+alpha (4), RGB (2), RGBA (6), with a
// tRNS key when a single fully-transparent value can stand in for alpha.
//
// Palette order matters: the filter stage works on palette indices, so
// colours that sit next to each other in the picture should sit close
// together in the palette. Besides the two classic orders (by count, by
// luminance) this also tries a greedy nearest-neighbour walk through colour
// space, which keeps neighbouring pixels' index differences small.
export interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

export interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  /** Filter choices this form is screened with. */
  filters: Array<number | string>;
}

export interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: Colour[] | null;
}

function wordsOf(rgba: Uint8Array): Uint32Array {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

/** Whether every pixel is opaque, whether every pixel is grey, and the colours when at most 256. */
export function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  // Read each colour back from its bytes, never from the word (endianness).
  const colours = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c) as number };
      });
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value (grey or RGB) the image may key by tRNS
 * instead of an alpha channel: every pixel opaque or that exact value at
 * alpha 0, and no opaque pixel of the same value. Null when there is none.
 */
export function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA. */
export function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];

/** Squared distance in RGB space (alpha handled separately, see paletteOrder). */
function dist2(a: Colour, b: Colour): number {
  const dr = a.rgba[0] - b.rgba[0];
  const dg = a.rgba[1] - b.rgba[1];
  const db = a.rgba[2] - b.rgba[2];
  return dr * dr + dg * dg + db * db;
}

/**
 * A palette's entries in the order a trial writes them: the transparent
 * ones first (by alpha, so tRNS stays short), then by `order`:
 * - 'count': most used first (small indices for common colours);
 * - 'luminance': darkest first;
 * - 'walk': greedy nearest-neighbour walk from the most-used colour, so
 *   colours that look alike get nearby indices;
 * - 'rgb': lexicographic by (r, g, b).
 */
function paletteOrder(colours: Colour[], order: string): Colour[] {
  const transparentFirst = (x: Colour, y: Colour): number => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    return 0;
  };
  if (order === 'walk') {
    const rest = [...colours].sort(transparentFirst);
    // Keep the transparent head in place, walk only the opaque tail: the
    // walk is what the filter stage sees, and transparent entries are few.
    const head: Colour[] = [];
    while (rest.length > 0 && rest[0].rgba[3] !== 255) head.push(rest.shift() as Colour);
    const out: Colour[] = [...head];
    if (rest.length > 0) {
      // Start at the most-used remaining colour.
      let best = 0;
      for (let i = 1; i < rest.length; i++) if (rest[i].count > rest[best].count) best = i;
      let cur = rest.splice(best, 1)[0];
      out.push(cur);
      while (rest.length > 0) {
        let bi = 0;
        let bd = Infinity;
        for (let i = 0; i < rest.length; i++) {
          const d = dist2(cur, rest[i]);
          if (d < bd) {
            bd = d;
            bi = i;
          }
        }
        cur = rest.splice(bi, 1)[0];
        out.push(cur);
      }
    }
    return out;
  }
  return [...colours].sort((x, y) => {
    const t = transparentFirst(x, y);
    if (t !== 0) return t;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    if (order === 'rgb') return x.rgba[0] - y.rgba[0] || x.rgba[1] - y.rgba[1] || x.rgba[2] - y.rgba[2] || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

/** The palette form: {plte, trns, indices}. */
function paletteForm(rgba: Uint8Array, colours: Colour[], order: string): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]) as number;
  return { plte, trns, indices };
}

export const CHANNEL_FILTERS: Array<number | string> = [0, 1, 2, 4, 'minsum', 'pairs', 'brute'];

/** The forms the screen tries for an image. */
export function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', [0] as Array<number | string>],
      ['luminance', [0, 'minsum', 'brute'] as Array<number | string>],
      ['walk', [0, 'minsum', 'brute'] as Array<number | string>],
      ['rgb', [0] as Array<number | string>],
    ] as Array<[string, Array<number | string>]>) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct] as number;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: CHANNEL_FILTERS });
  return forms;
}

/** Bytes a form's PLTE and tRNS chunks take in its file (12 bytes of length, type and CRC around each). */
export const chunkBytes = (form: Form): number =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
