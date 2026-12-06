# Frontend Design Engineering Rules

1. **Design System Grounding (`DESIGN.md`):**
   - Always read `./DESIGN.md` before creating or modifying any UI component.
   - Enforce the exact hex colors, typography scale (IBM Plex Sans / IBM Plex Mono), spacing tokens, border radii, and button elevation defined in `./DESIGN.md` (Perplexity teal-navy ink + Databricks data-platform operational surfaces).

2. **Visual Craft & Contrast Governance (Impeccable & Taste-Skill):**
   - Use `.agents/skills/impeccable` (`Operate` mode) and read `.agents/skills/impeccable/reference/craft-floor.md` before UI edits.
   - Use purposeful Teal → Ocean Blue (`#0D9488 → #0284C7`) brand gradients and color-coded KPI accents with guaranteed ≥ 4.5:1 WCAG text contrast across light panels and dark log toolbars. Never invent telemetry or place emoji icon tiles.
   - Keep motion purposeful and continuous on live architecture/pipeline diagrams (with user-controllable Pause/Resume toggles and `prefers-reduced-motion: reduce` support), and never animate data rows on 1-second telemetry polls.

3. **UX & Accessibility Audit (Vercel Web Design Guidelines):**
   - Audit changes against `.agents/skills/web-design-guidelines/references/command.md`.
   - Minimum hit target 32px desktop / 44px touch; preserve browser zoom; theme focus outlines, `::selection`, and `caret-color`.
   - Every async button must display `<Spinner />`, `aria-busy`, and a clear pending label.

4. **Closed-Loop Browser QA:**
   - After building (`cd dashboard && npm test && npm run build`), inspect the live dashboard (`optimus dashboard`) at desktop and mobile widths via Playwright MCP or browser tools to verify buttons, dialogs, motion graphics, and overflow before finishing.
