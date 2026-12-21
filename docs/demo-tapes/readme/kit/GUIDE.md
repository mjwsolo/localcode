# Design system

Use `tokens.css` for every colour, radius, shadow and font. Never hard-code a colour.

## How to choose a token
1. Purpose first: page or panel background (`--surface-*`), component fill (`--fill-*`),
   text (`--text-*`), stroke (`--border-*`), status feedback (`--status-*`), shadow (`--shadow-elevation-*`).
2. Then contrast: primary > secondary > tertiary > disabled.
3. On a dark or accent fill such as `--fill-active`, use the matching `-inverse` token for content.

## Rules
- Surfaces: `--surface-base` is the page, `--surface-primary` is panels and cards, `--surface-secondary` is side panels.
- Fills: `--fill-primary` for primary buttons, `--fill-subtle` and `--fill-muted` for tags, badges and secondary buttons.
- Text: `--text-primary` body, `--text-secondary` supporting, `--text-tertiary` captions.
  Coloured text uses `--text-information`, `--text-success`, `--text-warning`, `--text-error`.
- Status fills and dots use `--status-*`; they are not for text.
- Borders: `--border-divider` for dividers, `--border-secondary` for inputs and cards.
- Corners are square: every radius token is 0 except `--rad-round` for pills, dots and avatars.
- Elevation: `--shadow-elevation-1` for cards, `-2` for popovers, `-3` and `-4` for dialogs. Use it sparingly; prefer borders.
- Type: `--font-sans` for UI, `--font-mono` for code, ids and numbers in tables. Weights 300, 400 and 600 only.
  Sizes 12, 14, 16, 20, 24, 32. Labels are 12px, uppercase is not used.
- Spacing on a 4px grid: 4, 8, 12, 16, 24, 32.
- Density is high and calm: thin rules, generous whitespace, no gradients, no rounded cards.

## Components
`components.css` has ready-made classes. Build pages by composing them; write new CSS only for layout that is specific to the page.
Load `design/tokens.css` then `design/components.css`, and put `class="dark"` on `<html>` for the dark theme.

- Shell: `.app` > `.topbar` (+ `.topbar-title`, `.topbar-spacer`) and `.shell` > `.side` + `.main`.
- Side list: `.section-label`, rows are `.nav-item` (`.is-active`) holding a `.dot`, a `.nav-title` and a `.nav-meta`.
- Dots: `.dot` with `.dot-success`, `.dot-error`, `.dot-warning`, `.dot-info`, `.dot-accent`.
- Tiles: `.stats` > `.stat` > `.stat-label` + `.stat-value` (+ `.stat-unit`). Panels: `.card`, `.card-title`, `.card-sub`.
- Badges: `.badge` plus `.badge-solid`, `.badge-accent`, `.badge-success`, `.badge-error`, `.badge-warning`, `.badge-info`.
- Buttons: `.btn` plus `.btn-primary`, `.btn-secondary`, `.btn-ghost`. Filters: `.tabs` > `.tab` (`.is-active`). Search: `.input`. Row of controls: `.toolbar`.
- Tables: `.table`, numeric cells `.num`, code cells `.mono`.
- Timelines: `.timeline` > `.tl-row` > `.tl-time`, a badge, `.tl-text`, `.tl-bar` > `i` (set its width as a percentage), a `.num` value.
- Empty state: `.empty`.
