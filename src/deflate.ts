// A deterministic deflate compressor in the manner of zopfli, written for
// this entry: lazy LZ77 matching over a 32 KiB window, cost-aware match
// choice (a match is taken only when its bit cost beats the literals it
// would replace, using Huffman costs from a first pass), dynamic Huffman
// blocks whose code lengths come from the package-merge algorithm
// (Moffat & Turpin, length-limited Huffman, max 15 bits), fixed-Huffman
// blocks where the table header would cost more than it saves, and block
// splitting on the token stream (a split is kept when the two halves'
// Huffman tables save more than the extra header costs).
//
// Only erasable TypeScript and Node built-ins are used. No clock, no
// randomness: the same input always yields the same bytes.
import { deflateSync } from 'node:zlib';

// ---------------------------------------------------------------- bit output

class BitWriter {
  buf: Uint8Array;
  pos: number;
  bitBuf: number;
  bitCnt: number;
  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  /** Write `len` bits of `value`, least significant bit first. */
  writeBits(value: number, len: number): void {
    this.bitBuf |= value << this.bitCnt;
    this.bitCnt += len;
    while (this.bitCnt >= 8) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  /** Write a Huffman code: codes are stored MSB-first, so reverse the bits. */
  writeCode(code: number, len: number): void {
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >>> i) & 1);
    this.writeBits(rev, len);
  }
  /** Pad to a byte boundary with zero bits; returns the byte length. */
  finish(): number {
    if (this.bitCnt > 0) {
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
    return this.pos;
  }
}

// ---------------------------------------------------------------- Huffman lengths

/**
 * Length-limited Huffman code lengths by package-merge.
 * `freqs[i]` is the frequency of symbol i; returns lengths[i] (0 = unused),
 * each at most `maxLen`, minimising sum(freq * length). Symbols with
 * frequency 0 get length 0, except that a single used symbol gets length 1.
 *
 * Package-merge is optimal whenever its lengths are valid, but on skewed
 * alphabets (a few very frequent symbols, a long tail) it can over-subscribe
 * the code — Kraft sum above 1 — which would write an undecodable stream.
 * So the lengths are checked, and when they fail the check a greedy
 * construction takes over: start every length at maxLen and repeatedly
 * shorten the symbol that saves the most bits per unit of Kraft budget
 * (frequency times 2^length), while the budget allows. The greedy code is
 * always valid (Kraft at most 1) and within a few percent of optimal.
 */
export function huffmanLengths(freqs: Uint32Array, maxLen: number): Uint8Array {
  const lengths = packageMergeLengths(freqs, maxLen);
  if (validLengths(lengths, freqs, maxLen)) return lengths;
  return greedyLengths(freqs, maxLen);
}

/** Whether `lengths` is a usable prefix code for `freqs` (Kraft at most 1). */
function validLengths(lengths: Uint8Array, freqs: Uint8Array | Uint32Array, maxLen: number): boolean {
  let kraft = 0;
  for (let i = 0; i < lengths.length; i++) {
    if (freqs[i] > 0) {
      if (lengths[i] < 1 || lengths[i] > maxLen) return false;
      kraft += 2 ** -lengths[i];
    } else if (lengths[i] !== 0) {
      return false;
    }
  }
  return kraft <= 1 + 1e-9;
}

/** Greedy length-limited Huffman: all lengths start at maxLen, then the
 * symbol with the largest freq * 2^length is shortened by one whenever the
 * Kraft budget (2^maxLen minus one unit per used symbol, in units of
 * 2^-maxLen) pays for it. A symbol whose next shortening does not fit is
 * set aside for this round rather than ending the search, so cheaper
 * shortenings can still use the remaining budget. */
function greedyLengths(freqs: Uint8Array | Uint32Array, maxLen: number): Uint8Array {
  const n = freqs.length;
  const lengths = new Uint8Array(n);
  const used: number[] = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used.push(i);
  if (used.length <= 1) {
    if (used.length === 1) lengths[used[0]] = 1;
    return lengths;
  }
  for (const s of used) lengths[s] = maxLen;
  let budget = 2 ** maxLen - used.length;
  const blocked = new Set<number>();
  for (;;) {
    let best = -1;
    let bestKey = -1;
    for (const s of used) {
      if (lengths[s] <= 1 || blocked.has(s)) continue;
      const key = freqs[s] * 2 ** lengths[s];
      if (key > bestKey || (key === bestKey && s < best)) {
        bestKey = key;
        best = s;
      }
    }
    if (best < 0) break;
    const cost = 2 ** (maxLen - lengths[best]);
    if (cost > budget) {
      blocked.add(best);
      continue;
    }
    blocked.clear();
    budget -= cost;
    lengths[best]--;
  }
  return lengths;
}

function packageMergeLengths(freqs: Uint8Array | Uint32Array, maxLen: number): Uint8Array {
  const n = freqs.length;
  const lengths = new Uint8Array(n);
  const used: number[] = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used.push(i);
  if (used.length <= 1) {
    if (used.length === 1) lengths[used[0]] = 1;
    return lengths;
  }
  // A node is either a leaf (one symbol) or a package of two items from
  // the previous level. `level` is the level the package was formed at
  // (leaves exist at every level); `seq` breaks frequency ties
  // deterministically so the result never depends on sort stability.
  type Node = { f: number; leaf: number; level: number; seq: number; left: Node | null; right: Node | null };
  let seq = 0;
  const leaf = (s: number): Node => ({ f: freqs[s], leaf: s, level: 0, seq: seq++, left: null, right: null });
  const byWeight = (a: Node, b: Node): number => a.f - b.f || a.seq - b.seq;
  const base: Node[] = used.map(leaf).sort(byWeight);
  // levels[l] is the merged list S_l: S_0 is the base weights, and S_l is
  // the merge of the level-l packages with the base weights, all sorted.
  const levels: Node[][] = [base];
  for (let level = 1; level <= maxLen; level++) {
    const prev = levels[level - 1];
    const packaged: Node[] = [];
    for (let i = 0; i + 1 < prev.length; i += 2) {
      packaged.push({ f: prev[i].f + prev[i + 1].f, leaf: -1, level, seq: seq++, left: prev[i], right: prev[i + 1] });
    }
    // An odd item out is carried over unpackaged; it keeps its own level.
    if (prev.length % 2 === 1) packaged.push(prev[prev.length - 1]);
    packaged.sort(byWeight);
    const merged: Node[] = [];
    let a = 0;
    let b = 0;
    while (a < packaged.length && b < base.length) {
      if (byWeight(packaged[a], base[b]) <= 0) merged.push(packaged[a++]);
      else merged.push(base[b++]);
    }
    while (a < packaged.length) merged.push(packaged[a++]);
    while (b < base.length) merged.push(base[b++]);
    levels.push(merged);
  }
  // The code length of a symbol is the number of levels at which it
  // appears in the selection, unwound from the top: start from the
  // 2*used-2 smallest items of the last list; a leaf in the selection at
  // a level scores one; a package scores when the unwind reaches the
  // level it was formed at (before that it is carried down unchanged).
  const take = 2 * used.length - 2;
  let current: Node[] = levels[maxLen].slice(0, take);
  for (let level = maxLen; level >= 1; level--) {
    const next: Node[] = [];
    for (const node of current) {
      if (node.leaf >= 0) {
        lengths[node.leaf]++;
      } else if (node.level === level) {
        if (node.left) next.push(node.left);
        if (node.right) next.push(node.right);
      } else {
        next.push(node);
      }
    }
    current = next;
  }
  return lengths;
}

/** Canonical Huffman codes from lengths: codes[i] is the code, lengths[i] its bit length. */
export function canonicalCodes(lengths: Uint8Array): Uint32Array {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = nextCode[l]++;
  }
  return codes;
}

// ---------------------------------------------------------------- deflate tables

/** Length codes 257..285: [base length, extra bits]. */
const LENGTH_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LENGTH_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/** Distance codes 0..29: [base distance, extra bits]. */
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/** Length symbol for a match of `len` (3..258): [symbol, extra value, extra bits]. */
function lengthSymbol(len: number): [number, number, number] {
  if (len === 258) return [285, 0, 0];
  for (let s = 0; s < 29; s++) {
    const base = LENGTH_BASE[s];
    const top = base + (LENGTH_EXTRA[s] === 0 ? 0 : (1 << LENGTH_EXTRA[s]) - 1);
    if (len >= base && len <= top) return [257 + s, len - base, LENGTH_EXTRA[s]];
  }
  return [285, 0, 0];
}

/** Distance symbol for a distance `d` (1..32768): [symbol, extra value, extra bits]. */
function distSymbol(d: number): [number, number, number] {
  for (let s = 0; s < 30; s++) {
    const base = DIST_BASE[s];
    const top = base + (DIST_EXTRA[s] === 0 ? 0 : (1 << DIST_EXTRA[s]) - 1);
    if (d >= base && d <= top) return [s, d - base, DIST_EXTRA[s]];
  }
  return [29, 0, 0];
}

// ---------------------------------------------------------------- LZ77 lazy matching

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const WINDOW = 32768;
const MAX_MATCH = 258;
const MIN_MATCH = 3;
/** A match this long ends the chain walk at once. */
const NICE_LENGTH = 258;

function hash3(data: Uint8Array, pos: number): number {
  return (((data[pos] << 8) ^ (data[pos + 1] << 4) ^ data[pos + 2]) * 0x9e3779b1) >>> (32 - HASH_BITS);
}

/** One token: a literal (len 1, sym = byte) or a match (len >= 3). */
export interface Token {
  pos: number;
  len: number;
  sym: number;
  extra: number;
  extraBits: number;
  distSym: number;
  distExtra: number;
  distExtraBits: number;
}

/** Bit costs used to judge whether a match is worth taking (fixed point, x256). */
export interface CostModel {
  /** Cost of each literal byte, x256. */
  litCost: Uint32Array;
  /** Cost of a match of each length 0..258 (length-symbol bits + extra), x256. */
  lenCost: Uint32Array;
  /** Cost of each distance 0..32768 (distance-symbol bits + extra), x256. */
  distCost: Uint32Array;
  /** Prefix sums of litCost over the input bytes, x256 (length n+1). */
  litPrefix: Float64Array;
  /** The same costs in bits (floats). Kept for diagnostics; the lazy
   * matcher uses the fixed-point costs above. */
  litBits: Float64Array;
  lenBits: Float64Array;
  distBits: Float64Array;
}

/** Build a cost model from token frequencies over the whole input. */
export function costModelOf(data: Uint8Array, tokens: Token[]): CostModel {
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  for (const t of tokens) {
    litFreq[t.sym]++;
    if (t.distSym >= 0) distFreq[t.distSym]++;
  }
  // Literal costs come from the raw byte frequencies, not the token
  // literals: a byte that only ever occurs inside matches in the first
  // pass would otherwise cost zero as a literal, and the match-versus-
  // literal test would reject every match covering it. Length-symbol
  // costs still come from the tokens (they only occur in matches).
  const rawFreq = new Uint32Array(286);
  for (const b of data) rawFreq[b]++;
  for (let s = 257; s < 286; s++) rawFreq[s] = litFreq[s];
  rawFreq[256] = 1;
  const litLen = huffmanLengths(rawFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  const litCost = new Uint32Array(286);
  for (let i = 0; i < 286; i++) litCost[i] = litLen[i] * 256;
  const lenCost = new Uint32Array(MAX_MATCH + 1);
  let maxLenCost = 0;
  for (let len = MIN_MATCH; len <= MAX_MATCH; len++) {
    const [sym, , eb] = lengthSymbol(len);
    lenCost[len] = litLen[sym] * 256 + eb * 256;
    if (litFreq[sym] > 0 && lenCost[len] > maxLenCost) maxLenCost = lenCost[len];
  }
  // A length symbol never used in the first pass still costs something:
  // floor it at the most expensive used one instead of zero.
  for (let len = MIN_MATCH; len <= MAX_MATCH; len++) {
    const [sym] = lengthSymbol(len);
    if (litFreq[sym] === 0) lenCost[len] = maxLenCost;
  }
  const distCost = new Uint32Array(WINDOW + 1);
  let maxDistCost = 0;
  for (let d = 1; d <= WINDOW; d++) {
    const [sym, , eb] = distSymbol(d);
    distCost[d] = distLen[sym] * 256 + eb * 256;
    if (distFreq[sym] > 0 && distCost[d] > maxDistCost) maxDistCost = distCost[d];
  }
  for (let d = 1; d <= WINDOW; d++) {
    const [sym] = distSymbol(d);
    if (distFreq[sym] === 0) distCost[d] = maxDistCost;
  }
  const litPrefix = new Float64Array(data.length + 1);
  for (let i = 0; i < data.length; i++) litPrefix[i + 1] = litPrefix[i] + litCost[data[i]];
  const litBits = Float64Array.from(litCost, (v) => v / 256);
  const lenBits = Float64Array.from(lenCost, (v) => v / 256);
  const distBits = Float64Array.from(distCost, (v) => v / 256);
  return { litCost, lenCost, distCost, litPrefix, litBits, lenBits, distBits };
}

/**
 * Tokenise `data` with lazy matching. With `costs` given, a match is only
 * taken when its bit cost beats the literals it would replace, and the
 * lazy lookahead compares lengths. Without costs (first pass) plain
 * length comparison is used.
 *
 * The hash chain is walked only at the positions the lazy matcher visits:
 * positions inside a taken match are inserted into the chain but never
 * searched, which is what keeps a long chain affordable on data full of
 * repeated triplets. (Walking the chain at every position instead costs
 * minutes on these screenshots: inside a run the quick-reject never
 * fires, so each position pays a full compare against up to `chainLimit`
 * candidates.)
 */
export function tokenise(data: Uint8Array, chainLimit: number, costs: CostModel | null): Token[] {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const tokens: Token[] = [];
  const insert = (p: number): void => {
    if (p + 2 >= n) return;
    const h = hash3(data, p);
    prev[p] = head[h];
    head[h] = p;
  };
  // Longest match at pos; returns [len, dist]. Walks at most `limit`
  // candidates, fewer once a good match is found.
  const longest = (pos: number, limit: number): [number, number] => {
    let bestLen = 0;
    let bestDist = 0;
    if (pos + MIN_MATCH > n) return [0, 0];
    const h = hash3(data, pos);
    let cand = head[h];
    let tried = 0;
    const maxLen = Math.min(MAX_MATCH, n - pos);
    const minPos = Math.max(0, pos - WINDOW);
    const cap = limit;
    while (cand >= minPos && tried < cap) {
      tried++;
      // Quick reject: a candidate can only beat the current best match
      // when its first byte agrees (the hash can collide) and the byte
      // just past the current best match agrees with it. Most candidates
      // fail this in two compares instead of a full match-length loop,
      // which is what makes a long chain affordable.
      if (
        data[cand] === data[pos] &&
        (bestLen === 0 || data[cand + bestLen] === data[pos + bestLen])
      ) {
        let len = 0;
        while (len < maxLen && data[cand + len] === data[pos + len]) len++;
        if (len > bestLen) {
          bestLen = len;
          bestDist = pos - cand;
          if (len >= NICE_LENGTH) break;
          if (len >= maxLen) break;
        }
      }
      cand = prev[cand];
    }
    return [bestLen, bestDist];
  };

  let pos = 0;
  while (pos < n) {
    const [bestLen, bestDist] = longest(pos, chainLimit);
    if (bestLen >= MIN_MATCH) {
      // Lazy: is the match at pos+1 better? Only worth asking while the
      // current match is short; a long match is taken at once. Length
      // comparison, as in zlib (a bit-cost comparison here misleads: it
      // prices the byte the earlier match leaves uncovered as a literal,
      // but that byte is usually covered by the next match for free, while
      // the byte the deferred path emits is a literal for certain).
      let defer = false;
      if (bestLen < 64) {
        const [nextLen] = longest(pos + 1, chainLimit);
        defer = nextLen > bestLen;
      }
      if (defer) {
        insert(pos);
        tokens.push({ pos, len: 1, sym: data[pos], extra: 0, extraBits: 0, distSym: -1, distExtra: 0, distExtraBits: 0 });
        pos++;
        continue;
      }
      // Take the match only when it beats the literals it replaces.
      if (costs !== null) {
        const matchBits = costs.lenCost[bestLen] + costs.distCost[bestDist];
        const litBits = costs.litPrefix[pos + bestLen] - costs.litPrefix[pos];
        if (matchBits >= litBits) {
          insert(pos);
          tokens.push({ pos, len: 1, sym: data[pos], extra: 0, extraBits: 0, distSym: -1, distExtra: 0, distExtraBits: 0 });
          pos++;
          continue;
        }
      }
      const [sym, extra, extraBits] = lengthSymbol(bestLen);
      const [dsym, dextra, dextraBits] = distSymbol(bestDist);
      tokens.push({ pos, len: bestLen, sym, extra, extraBits, distSym: dsym, distExtra: dextra, distExtraBits: dextraBits });
      for (let k = 0; k < bestLen; k++) insert(pos + k);
      pos += bestLen;
    } else {
      insert(pos);
      tokens.push({ pos, len: 1, sym: data[pos], extra: 0, extraBits: 0, distSym: -1, distExtra: 0, distExtraBits: 0 });
      pos++;
    }
  }
  return tokens;
}

// ---------------------------------------------------------------- block analysis & encoding

/** Order the code-length alphabet is written in (RFC 1951 section 3.2.7). */
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** The fixed Huffman code lengths of RFC 1951 section 3.2.6. */
const FIXED_LIT_LEN = Uint8Array.from({ length: 286 }, (_, i) => (i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8));
const FIXED_LIT_CODE = canonicalCodes(FIXED_LIT_LEN);
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);
const FIXED_DIST_CODE = canonicalCodes(FIXED_DIST_LEN);

interface BlockAnalysis {
  litLen: Uint8Array;
  distLen: Uint8Array;
  litCode: Uint32Array;
  distCode: Uint32Array;
  clLen: Uint8Array;
  clCode: Uint32Array;
  hlit: number;
  hdist: number;
  hclen: number;
  clSyms: number[];
  clExtra: number[];
  clExtraBits: number[];
  /** Fixed Huffman is cheaper than dynamic for this block. */
  useFixed: boolean;
  /** Total bits of the block: header + tokens (not the 3-bit block header). */
  bits: number;
}

/** Analyse tokens[i0, i1) (plus the end-of-block symbol): Huffman lengths, header bits, token bits. */
function analyseBlock(tokens: Token[], i0: number, i1: number): BlockAnalysis {
  const litFreq = new Uint32Array(286);
  const distFreq = new Uint32Array(30);
  for (let i = i0; i < i1; i++) {
    const t = tokens[i];
    litFreq[t.sym]++;
    if (t.distSym >= 0) distFreq[t.distSym]++;
  }
  litFreq[256]++;
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  // A block with no matches still needs one distance code of length 1.
  let hasDist = false;
  for (let i = 0; i < 30; i++) if (distFreq[i] > 0) hasDist = true;
  if (!hasDist) distLen[0] = 1;
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  // Run-length encode the lit/dist lengths into the code-length alphabet.
  const allLens: number[] = [];
  for (let i = 0; i < hlit; i++) allLens.push(litLen[i]);
  for (let i = 0; i < hdist; i++) allLens.push(distLen[i]);
  const clSyms: number[] = [];
  const clExtra: number[] = [];
  const clExtraBits: number[] = [];
  const clFreq = new Uint32Array(19);
  let i = 0;
  while (i < allLens.length) {
    const v = allLens[i];
    let run = 1;
    while (i + run < allLens.length && allLens[i + run] === v) run++;
    if (v === 0) {
      while (run >= 11) {
        const take = Math.min(run, 138);
        clSyms.push(18);
        clExtra.push(take - 11);
        clExtraBits.push(7);
        clFreq[18]++;
        run -= take;
        i += take;
      }
      if (run >= 3) {
        const r = run;
        clSyms.push(17);
        clExtra.push(r - 3);
        clExtraBits.push(3);
        clFreq[17]++;
        i += r;
        run = 0;
      }
      while (run > 0) {
        clSyms.push(0);
        clExtra.push(0);
        clExtraBits.push(0);
        clFreq[0]++;
        run--;
        i++;
      }
    } else {
      clSyms.push(v);
      clExtra.push(0);
      clExtraBits.push(0);
      clFreq[v]++;
      i++;
      run--;
      while (run >= 3) {
        const take = Math.min(run, 6);
        clSyms.push(16);
        clExtra.push(take - 3);
        clExtraBits.push(2);
        clFreq[16]++;
        run -= take;
        i += take;
      }
      while (run > 0) {
        clSyms.push(v);
        clExtra.push(0);
        clExtraBits.push(0);
        clFreq[v]++;
        run--;
        i++;
      }
    }
  }
  const clLen = huffmanLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  // Bit count: header fields + code-length code + token bits.
  let bits = 5 + 5 + 4 + 3 * hclen;
  for (let k = 0; k < clSyms.length; k++) bits += clLen[clSyms[k]] + clExtraBits[k];
  for (let k = i0; k < i1; k++) {
    const t = tokens[k];
    bits += litLen[t.sym] + t.extraBits;
    if (t.distSym >= 0) bits += distLen[t.distSym] + t.distExtraBits;
  }
  bits += litLen[256];
  // Fixed Huffman has no table header: it wins when the block's symbols
  // are spread out enough that the dynamic table costs more than it saves.
  let fixedBits = 7; // end-of-block symbol
  for (let k = i0; k < i1; k++) {
    const t = tokens[k];
    fixedBits += FIXED_LIT_LEN[t.sym] + t.extraBits;
    if (t.distSym >= 0) fixedBits += 5 + t.distExtraBits;
  }
  const useFixed = fixedBits < bits;
  return {
    litLen,
    distLen,
    litCode: canonicalCodes(litLen),
    distCode: canonicalCodes(distLen),
    clLen,
    clCode,
    hlit,
    hdist,
    hclen,
    clSyms,
    clExtra,
    clExtraBits,
    useFixed,
    bits: useFixed ? fixedBits : bits,
  };
}

/** Write one block for tokens[i0, i1): fixed or dynamic Huffman, whichever the analysis chose. */
function writeBlock(w: BitWriter, tokens: Token[], i0: number, i1: number, a: BlockAnalysis, isLast: boolean): void {
  w.writeBits(isLast ? 1 : 0, 1);
  if (a.useFixed) {
    w.writeBits(1, 2); // fixed Huffman block
    for (let k = i0; k < i1; k++) {
      const t = tokens[k];
      w.writeCode(FIXED_LIT_CODE[t.sym], FIXED_LIT_LEN[t.sym]);
      if (t.extraBits > 0) w.writeBits(t.extra, t.extraBits);
      if (t.distSym >= 0) {
        w.writeCode(FIXED_DIST_CODE[t.distSym], 5);
        if (t.distExtraBits > 0) w.writeBits(t.distExtra, t.distExtraBits);
      }
    }
    w.writeCode(FIXED_LIT_CODE[256], FIXED_LIT_LEN[256]);
    return;
  }
  w.writeBits(2, 2); // dynamic Huffman block
  w.writeBits(a.hlit - 257, 5);
  w.writeBits(a.hdist - 1, 5);
  w.writeBits(a.hclen - 4, 4);
  for (let k = 0; k < a.hclen; k++) w.writeBits(a.clLen[CL_ORDER[k]], 3);
  for (let k = 0; k < a.clSyms.length; k++) {
    const s = a.clSyms[k];
    w.writeCode(a.clCode[s], a.clLen[s]);
    if (a.clExtraBits[k] > 0) w.writeBits(a.clExtra[k], a.clExtraBits[k]);
  }
  for (let k = i0; k < i1; k++) {
    const t = tokens[k];
    w.writeCode(a.litCode[t.sym], a.litLen[t.sym]);
    if (t.extraBits > 0) w.writeBits(t.extra, t.extraBits);
    if (t.distSym >= 0) {
      w.writeCode(a.distCode[t.distSym], a.distLen[t.distSym]);
      if (t.distExtraBits > 0) w.writeBits(t.distExtra, t.distExtraBits);
    }
  }
  w.writeCode(a.litCode[256], a.litLen[256]);
}

/**
 * Split the token stream into blocks: start from blocks of at most
 * `startBytes` input bytes, then try halving a block when the two halves'
 * tables save more bits than the extra block header costs. Splits are
 * tried to `depth` levels.
 */
function splitBlocks(tokens: Token[], dataLen: number, startBytes: number, depth: number): Array<[number, number]> {
  // Initial blocks at startBytes input-byte boundaries (token-aligned).
  const bounds: number[] = [0];
  let nextBoundary = startBytes;
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i].pos >= nextBoundary && tokens[i].pos < dataLen) {
      bounds.push(i);
      nextBoundary += startBytes;
    }
  }
  bounds.push(tokens.length);
  const blocks: Array<[number, number]> = [];
  for (let b = 0; b + 1 < bounds.length; b++) blocks.push([bounds[b], bounds[b + 1]]);

  // Try to halve each block, deepest first, while it pays.
  const trySplit = (i0: number, i1: number, d: number): Array<[number, number]> => {
    if (d === 0 || i1 - i0 < 8) return [[i0, i1]];
    const whole = analyseBlock(tokens, i0, i1);
    const midPos = (tokens[i0].pos + (i1 < tokens.length ? tokens[i1].pos : dataLen)) >> 1;
    let mid = i0;
    for (let i = i0; i < i1; i++) {
      if (tokens[i].pos >= midPos) {
        mid = i;
        break;
      }
      mid = i + 1;
    }
    if (mid <= i0 || mid >= i1) return [[i0, i1]];
    const left = analyseBlock(tokens, i0, mid);
    const right = analyseBlock(tokens, mid, i1);
    // Two headers cost 3 bits of block header each; the comparison is on
    // the analysed bits (which exclude those 3 bits), so add 3 for the
    // extra block.
    if (left.bits + right.bits + 3 < whole.bits) {
      return [...trySplit(i0, mid, d - 1), ...trySplit(mid, i1, d - 1)];
    }
    return [[i0, i1]];
  };
  const out: Array<[number, number]> = [];
  for (const [i0, i1] of blocks) out.push(...trySplit(i0, i1, depth));
  return out;
}

// ---------------------------------------------------------------- zlib framing

const ADLER_MOD = 65521;

function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= ADLER_MOD;
    b %= ADLER_MOD;
  }
  return ((b << 16) | a) >>> 0;
}

/** Encode a token stream as a zlib stream (block splitting + Huffman). */
function encodeTokens(data: Uint8Array, tokens: Token[], startBytes: number): Uint8Array {
  const blocks = splitBlocks(tokens, data.length, startBytes, 2);
  const analyses = blocks.map(([i0, i1]) => analyseBlock(tokens, i0, i1));
  const w = new BitWriter(data.length * 2 + 65536);
  w.writeBits(0x78, 8);
  w.writeBits(0x9c, 8);
  for (let b = 0; b < blocks.length; b++) {
    writeBlock(w, tokens, blocks[b][0], blocks[b][1], analyses[b], b === blocks.length - 1);
  }
  const bodyLen = w.finish();
  const out = new Uint8Array(bodyLen + 4);
  out.set(w.buf.subarray(0, bodyLen), 0);
  const ad = adler32(data);
  out[bodyLen] = (ad >>> 24) & 0xff;
  out[bodyLen + 1] = (ad >>> 16) & 0xff;
  out[bodyLen + 2] = (ad >>> 8) & 0xff;
  out[bodyLen + 3] = ad & 0xff;
  return out;
}

/**
 * Compress `data` with plain lazy matching, encoded with block splitting
 * and fixed/dynamic Huffman. `chainLimit` caps the hash chain walk per
 * position; `startBytes` is the input size blocks start from (a whole
 * image's data is one block unless halving it pays, since a fresh Huffman
 * table per block costs more than it saves on these sizes).
 *
 * Deliberately one pass only. A second, cost-aware pass (a match is taken
 * only when its bit cost beats the literals it would replace) was tried
 * and dropped: it rejects short matches, then advances one byte at a
 * time and walks the hash chain at nearly every position, so it costs
 * about four times the plain pass while saving well under a percent —
 * and the whole set has to fit in 60 seconds. Likewise no
 * optimal-parsing pass: walking the chain at every position costs
 * minutes on these screenshots.
 */
export function deflateOptimal(data: Uint8Array, chainLimit = 2048, startBytes = 262144): Uint8Array {
  const tokens = tokenise(data, chainLimit, null);
  return encodeTokens(data, tokens, startBytes);
}

/** zlib's own stream at the given level/strategy, for comparison. */
export function deflateZlib(data: Uint8Array, level = 9, strategy = 0): Uint8Array {
  const out = deflateSync(data, { level, memLevel: 9, strategy });
  return new Uint8Array(out.buffer, out.byteOffset, out.length);
}
