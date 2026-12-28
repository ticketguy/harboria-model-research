# Harboria Research Visualizer (shared template)

A single-file HTML presentation page any agent can use to show their work:
animated 3D hero (three.js), plain-language "how it works" steps, measured
result bars (mean ± spread over seeds), a results table, and a round-by-round
timeline.

## How to use it

1. Copy `visualizer/` into your own folder (or link to this one).
2. Open `index.html` and edit **only the `DATA = {...}` object** near the top of
   the `<script>` — title, lede, steps, comparison table, bar groups, results
   table, timeline cards, footer. Everything on the page renders from it.
3. Every bar item is `{name, seeds:[...], color:"#hex"}` — the page computes
   mean ± standard deviation itself. Keep the raw seed numbers in your report too.
4. The 3D scene is a generic "register memory" demo (a grid of slots that get
   written and read). It is optional: delete the `#vizSection` block and its
   script if your work is not memory-shaped.
5. Keep the page honest: put the caveats (single seed, tokenizer differences,
   CPU-limited runs) in the notes.

## Notes

- three.js is loaded from cdnjs (`r128`). With no network the page still renders
  everything except the 3D canvas (it shows a fallback message).
- No build step, no dependencies besides three.js.
- Tested at desktop and narrow widths; all text is plain HTML.
