# Optimus console design system

Read this file before changing dashboard UI. Optimus is a working cluster console for operators monitoring Raspberry Pi training workers. Prioritize honest status, readable data, and clear next actions.

## Direction

Deep navy navigation, warm off-white canvas, white data surfaces, restrained teal interaction. Compact operational layouts rather than marketing sections. Use Lucide SVG icons, locally bundled IBM Plex Sans and IBM Plex Mono, and flat surfaces. No decorative gradients, emoji tiles, or invented telemetry.

## Color tokens

| Token | Hex | Role |
| --- | --- | --- |
| Canvas | #F6F7F5 | Main background |
| Surface | #FFFFFF | Panels and inputs |
| Navigation | #132A32 | Sidebar and terminal |
| Navigation text | #BACBD0 | Secondary sidebar text |
| Ink | #19313A | Primary text |
| Muted | #5D7078 | Supporting text |
| Border | #DCE3E1 | Dividers and controls |
| Action | #087F78 | Primary actions, links, focus, active training |
| Action hover | #06665F | Hovered primary actions |
| Action soft | #EAF5F2 | Selected and setup backgrounds |
| Success | #217044 | Verified healthy and completed |
| Success soft | #EDF7EF | Healthy status background |
| Warning | #8B580B | Unverified, stale, needs attention |
| Warning soft | #FFF7E8 | Warning background |
| Danger | #B33939 | Errors and destructive actions |
| Danger soft | #FFF0EE | Error background |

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

## Motion graphic

The worker health panel includes a compact SVG topology illustration using actual configured worker count and status colors. Show at most three worker glyphs and state when the count exceeds three. The traveling dot illustrates the configured connection, not measured network traffic. Replay is local and never probes or changes configuration. Entrance animations run on view changes or explicit replay, not on background polls.
