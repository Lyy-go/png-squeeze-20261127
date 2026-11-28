// The screen: every form (colour type / palette order) times every filter
// choice it is tried with, weighed by zlib at level 6, the smallest the
// winner, the first on a tie. Each candidate's weight includes its PLTE
// and tRNS chunks, so a palette that costs more than it saves loses.
import { deflateSync } from 'node:zlib';
import { chunkBytes, formsOf, type Form } from './forms.ts';
import { filtered, type FilterChoice } from './filters.ts';
import { ihdrOf, pngOf } from './png.ts';

export interface Screened {
  form: Form;
  choice: FilterChoice;
  data: Uint8Array;
  /** zlib stream of the winner (level 6), for callers that keep it. */
  zlib: Uint8Array;
  /** zlib bytes + PLTE/tRNS chunk bytes. */
  bytes: number;
}

export const SCREEN_LEVEL = 6;

/** The zlib setting every screen choice is weighed at. */
export function screenZlib(data: Uint8Array): Uint8Array {
  const out = deflateSync(data, { level: SCREEN_LEVEL, memLevel: 8 });
  return new Uint8Array(out.buffer, out.byteOffset, out.length);
}

/**
 * Every screen candidate, best first: each form times each filter choice
 * it is tried with, weighed by zlib at level 6 (plus PLTE/tRNS chunks).
 * The screen itself only needs the first; callers that brute-force or
 * recompress also look at the next ones.
 */
export function rankedScreen(rgba: Uint8Array, width: number, height: number, opts: { brute?: boolean } = {}): Screened[] {
  const brute = opts.brute ?? true;
  const out: Screened[] = [];
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      if (!brute && choice === 'brute') continue;
      // Every candidate keeps its own buffer: all of them are returned.
      const data = filtered(form.samples, width, height, form.bpp, choice as FilterChoice, new Uint8Array(size));
      const zlib = screenZlib(data);
      const bytes = zlib.length + chunks;
      out.push({ form, choice, data, zlib, bytes });
    }
  }
  out.sort((a, b) => a.bytes - b.bytes);
  return out;
}

/**
 * The screen's winner for an image. Brute force is screened unless
 * `brute` is false (the scale screen). A loser's filtered buffer is
 * reused by the next choice of the same size.
 */
export function screen(rgba: Uint8Array, width: number, height: number, opts: { brute?: boolean } = {}): Screened {
  const ranked = rankedScreen(rgba, width, height, opts);
  if (ranked.length === 0) throw new Error('no form screened');
  return ranked[0];
}

/** The PNG of an image of `form` whose IDAT holds the zlib stream `idat`. */
export function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}
