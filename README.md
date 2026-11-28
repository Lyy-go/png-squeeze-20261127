# png-squeeze-01 entry

Squeeze each 1280x720 screenshot into the smallest lossless PNG it can,
inside one 60-second wall for a set of eight. Node 22, built-ins only, no
network, no clock, no randomness: the same input always writes the same
bytes.

## How it works

Per image, in order:

1. **Screen every lossless form** (palette orders, grey/RGB/RGBA, tRNS
   key) times its filter choices with zlib at level 6, smallest first.
   The forms follow the kit's scale screen: at most 256 colours become a
   palette (ordered by count, by luminance, by a greedy nearest-neighbour
   walk in RGB space, or lexicographically); all-grey becomes grey
   (or grey+alpha); otherwise RGB, or RGBA when no transparent key
   covers the image. Filters are fixed 0/1/2/4, the PNG spec's minimum-sum
   heuristic, a fewest-distinct-byte-pairs heuristic, and brute force.
2. **Brute-force the per-row filter choice** of the best two forms (each
   filter weighed by zlib level 4 after the 32 KiB before the row). A
   brute candidate joins the final choice only when it wins the screen
   at level 6.
3. **Recompress every candidate two ways** — zlib level 9 and this
   entry's own lazy-matching deflate (hash chains, lazy lookahead,
   length-limited Huffman by package-merge with a greedy fallback) —
   and keep the smallest final stream.
4. **Write the PNG** (IHDR, PLTE/tRNS when the form has them, one IDAT,
   IEND) to `<output>/<id>/image.png`.

## Why it is shaped this way

The 60-second wall is the binding constraint, so every search is cut
by fixed work, never by the clock:

- The deflate is one plain lazy pass. A second, cost-aware pass was
  tried and dropped: it rejects short matches, then advances one byte
  at a time and walks the hash chain at nearly every position, so it
  costs about four times the plain pass. An optimal-parsing pass was
  tried and dropped for the same reason in the extreme: walking the
  hash chain at every position costs minutes on these screenshots
  (inside a run the quick-reject never fires).
- The hash chain is walked only at the positions the lazy matcher
  visits; positions inside a taken match are inserted but never
  searched.
- Blocks start at 256 KiB of input (a whole image's data is one block
  unless halving it pays), since a fresh Huffman table per block costs
  more than it saves on these sizes.
- zlib level 9 with the filtered-data strategy was tried and dropped:
  it never won on the practice set.

## Practice-set result

Scored with the kit's scorer on the practice set: **709,013 /
1,000,000** (all 8 instances exact, passed), in **21.1 s** for the set.
The house baseline (fixed Paeth + zlib level 9) scores 420,399 on the
same set. Per instance (bytes / points): i001 12,393 / 723.439,
i002 50,012 / 727.816, i003 105,970 / 678.543, i004 105,647 /
696.065, i005 16,548 / 742.394, i006 182,126 / 678.067,
i007 60,890 / 701.871, i008 24,505 / 723.906.

## Layout

- `main.ts` — entry point: read `<input>/<id>/image.png`, write
  `<output>/<id>/image.png`. Input and output directories come from
  `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` (default `/input` /
  `/output`).
- `src/png.ts` — CRC-32, chunk writing, PNG decoding (inflate +
  unfilter), filter rows, Paeth.
- `src/forms.ts` — image analysis (opaque/grey/colour count),
  transparent key, palette orders, the lossless forms.
- `src/filters.ts` — per-row filter choices: fixed, minsum, pairs,
  brute.
- `src/screen.ts` — the screen: weigh every form+filter with zlib
  level 6, best first.
- `src/deflate.ts` — the entry's own deflate: lazy LZ77 over hash
  chains, block splitting, fixed/dynamic Huffman, and the
  length-limited Huffman code lengths (package-merge, greedy fallback).
