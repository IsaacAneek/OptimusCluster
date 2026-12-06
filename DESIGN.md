# Optimus console design system

Read this file before changing dashboard UI. Optimus is a working cluster console for operators monitoring Raspberry Pi training workers. Prioritize honest status, readable data, and clear next actions.

## Direction

Vibrant daylight ML showcase console tailored for university demos and projector readability. Crisp white elevated cards (`14px` radius, soft multi-layer shadow) over an airy tinted `#F5F8FC` canvas with subtle ambient teal/sky radial washes, rich **Teal → Ocean Blue (`#0D9488 → #0284C7`)** brand gradients for primary actions, logo mark, meters, and SVG controller/pipeline hero badges, and multi-tone semantic KPI accents (Teal, Blue, Indigo, Amber) so every section pops visually while preserving ≥ 4.5:1 WCAG contrast on every control and badge. Dark slate `#1E293B` is reserved strictly for monospaced log terminals with explicit high-contrast `#334155` / `#F8FAFC` toolbar buttons.

## Color tokens

| Token | Hex | Role |
| --- | --- | --- |
| Canvas | #F7F9F8 | Main background |
| Surface / Rail | #FFFFFF | Panels, inputs, and light left navigation rail |
| Terminal | #1E293B | Monospaced log consoles only |
| Ink | #0F172A | Primary headings, metrics, and node labels |
| Muted | #526470 | Supporting text and metadata |
| Border | #E2E8E6 | Dividers, rail edge, and card hairlines |
| Action | #0F766E | Primary actions, active nav, links, focus, live flow |
| Action hover | #0B5E58 | Hovered primary actions |
| Action soft | #E6F6F3 | Active nav pill, setup banner, and controller diagram card |
| Success | #047857 | Verified healthy and completed |
| Success soft | #ECFDF5 | Healthy status and online node background |
| Warning | #B45309 | Unverified, stale, needs attention |
| Warning soft | #FFFBEB | Warning status background |
| Danger | #B91C1C | Errors and destructive actions |
| Danger soft | #FEF2F2 | Error status background |

Retain `--blue` as an alias for the action token for existing components. Status labels must accompany colors. An unknown worker is unverified, never healthy. Missing data uses an em dash, never an invented zero.

## Type, spacing, and surfaces

- Base: 16px; UI copy: 14px / 1.5; metadata: 12px / 1.5; panel headings: 16px / 1.4; page heading: 30px / 1.2, weight 600. Use tabular numerals for changing metrics. Mono only for identifiers, paths, and logs.
- Spacing scale: 4, 8, 12, 16, 20, 24, 32px. Desktop page padding: 32px; mobile: 16px. Panel gaps: 20px. Panel and node padding: 20px.
- Radii: buttons and inputs 6px, badges 4px, panels 10px, dialogs 12px. Borders define panels; no panel shadows. Primary buttons use a restrained inset highlight and teal shadow (0 3px 8px #087F7824), with a 1px hover lift and a .97 pressed scale. Disabled controls never lift. Dialog shadow: 0 24px 80px #132A3233.
- Sidebar: 232px, flat navy. Active item has a teal-tinted background and a visible leading indicator. Desktop summary metrics share a single white strip with vertical dividers.

## Interaction and responsiveness

- Focus outline: 2px action color, 3px offset. Provide a skip link and accessible labels for dialogs and icon buttons.
- Targets: minimum 32px desktop and 44px on touch layouts. Preserve zoom. Display a spinner and pending label on asynchronous action buttons. Disable only while necessary.
- Reduced motion disables animations. Button transitions last 160ms; page entrances use 360ms, dialogs 220ms. Animate transforms and opacity for motion, and name color transition properties explicitly. Decorative signals stop within 4 seconds and may be replayed on demand. Never animate data on every telemetry poll.
- Below 1200px, use two metric columns; below 1000px, stack overview panels. Below 760px, turn navigation into a horizontally scrollable strip, stack forms, wrap toolbar actions, and retain table scrolling inside panels. Never hide meaningful status to make content fit.
- Keep long node names, file paths, error messages, and dialog titles within their containers. Close buttons must retain their own space. Use native dialogs for focus containment, Escape, and restoration.

## Verification

Build and run frontend tests. Check the live app at desktop and mobile widths, all navigation destinations, job filtering, opening and closing a detail dialog, keyboard focus, and overflow. Use real screenshots. Do not run destructive cluster actions as part of visual QA.

Reference guidance: [Awesome DESIGN.md](https://github.com/voltagent/awesome-design-md), [Impeccable](https://github.com/pbakaus/impeccable), and [Vercel Web Interface Guidelines](https://github.com/vercel-labs/web-interface-guidelines). Tokens here are specific to Optimus.

## Motion graphics

- **Overview (`ClusterTopology`):** Compact SVG topology using actual configured worker count and status colors (at most 3 glyphs shown, noting when count exceeds 3). Per-branch signal pulses travel from controller to each reachable worker and dashed red wires mark unavailable nodes.
- **Storage & data (`StorageFlowGraphic`):** Illustrates the NFS (mDNS) → SHA-256 verification → worker local cache pipeline with real dataset/cache totals and a degraded broken-wire state when any worker mount is pinned to a stale IP.
- **Job detail (`DDPSyncGraphic`):** Illustrates Gloo DDP AllReduce synchronization across ranks and Rank 0 atomic checkpointing.
- Live architecture, pipeline, and DDP sync motion graphics loop continuously with seamless dash and packet cadence, offer local keyboard-accessible Pause/Resume controls, never trigger polls or mutations, and respect `prefers-reduced-motion` (disabling spatial animation while preserving subtle 120ms color/state transitions on buttons).
