// png-squeeze-01 entry: squeeze each 1280x720 screenshot into the smallest
// lossless PNG it can, inside one 60-second wall for a set of eight.
//
// Per image, in order:
//  1. Screen every lossless form (palette orders, grey/RGB/RGBA, tRNS key)
//     times its filter choices with zlib at level 6, smallest first.
//  2. Brute-force the per-row filter choice of the best two forms (each
//     filter weighed by zlib level 4 after the 32 KiB before the row);
//     a brute candidate joins the final choice only when it wins the
//     screen at level 6.
//  3. Recompress every candidate two ways — zlib level 9 and this
//     entry's own lazy-matching deflate — and keep the smallest stream.
//  4. Write the PNG (IHDR, PLTE/tRNS when the form has them, one IDAT,
//     IEND) to /output/<id>/image.png.
//
// Everything is a fixed amount of work per image: no clock, no randomness,
// no environment-dependent choices, so two runs write byte-identical files.
import { constants, deflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodePng } from './src/png.ts';
import { chunkBytes, type Form } from './src/forms.ts';
import { filtered, type FilterChoice } from './src/filters.ts';
import { pngOfForm, rankedScreen, screenZlib } from './src/screen.ts';
import { deflateOptimal } from './src/deflate.ts';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** A zlib stream as a plain Uint8Array (deflateSync returns a Buffer view). */
function zlibBytes(data: Uint8Array, level: number, strategy: number): Uint8Array {
  const out = deflateSync(data, { level, memLevel: 9, strategy });
  return new Uint8Array(out.buffer, out.byteOffset, out.length);
}

/**
 * The best final stream for one candidate's filtered data: the smallest of
 * its level-6 stream (already weighed by the screen), zlib level 9, and
 * this entry's own deflate, each weighed with the form's PLTE/tRNS
 * chunks. (zlib level 9 with the filtered-data strategy was tried and
 * dropped: it never won on the practice set, and each call costs ~0.4s.)
 */
function bestStream(form: Form, data: Uint8Array, level6: Uint8Array): Uint8Array {
  const chunks = chunkBytes(form);
  let best: Uint8Array = level6;
  let bestBytes = level6.length + chunks;
  const candidates: Uint8Array[] = [
    zlibBytes(data, 9, constants.Z_DEFAULT_STRATEGY),
    deflateOptimal(data),
  ];
  for (const stream of candidates) {
    const bytes = stream.length + chunks;
    if (bytes < bestBytes) {
      bestBytes = bytes;
      best = stream;
    }
  }
  return best;
}

function compressOne(rgba: Uint8Array, width: number, height: number): Uint8Array {
  // 1. The screen without brute force (the scale screen), best first.
  const ranked = rankedScreen(rgba, width, height, { brute: false });
  let winner = ranked[0];
  // 2. Brute force on the best two distinct forms, when a form is
  // screened with it. A brute candidate joins the final choice only when
  // it wins the screen at level 6 — a brute filter that loses badly there
  // never wins under the final compression either — and the final choice
  // between the screen winner and a brute candidate is made on the final
  // streams, not the level-6 ones: the two do not always agree.
  const candidates: Array<{ form: Form; data: Uint8Array; level6: Uint8Array }> = [
    { form: winner.form, data: winner.data, level6: winner.zlib },
  ];
  const seen = new Set<object>();
  let tried = 0;
  for (const cand of ranked) {
    if (tried >= 2) break;
    if (seen.has(cand.form)) continue;
    seen.add(cand.form);
    tried++;
    if (!cand.form.filters.includes('brute')) continue;
    const size = height * (width * cand.form.bpp + 1);
    const bruteData = filtered(cand.form.samples, width, height, cand.form.bpp, 'brute' as FilterChoice, new Uint8Array(size));
    const zlib = screenZlib(bruteData);
    const bytes = zlib.length + chunkBytes(cand.form);
    if (bytes < winner.bytes) {
      candidates.push({ form: cand.form, data: bruteData, level6: zlib });
    }
  }
  // 3. Recompress every candidate and keep the smallest final stream.
  let bestForm = candidates[0].form;
  let bestBytes = Infinity;
  let best: Uint8Array | null = null;
  for (const cand of candidates) {
    const stream = bestStream(cand.form, cand.data, cand.level6);
    const bytes = stream.length + chunkBytes(cand.form);
    if (bytes < bestBytes) {
      bestBytes = bytes;
      bestForm = cand.form;
      best = stream;
    }
  }
  return pngOfForm(width, height, bestForm, best as Uint8Array);
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const bytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodePng(bytes);
  const png = compressOne(rgba, width, height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), png);
}
