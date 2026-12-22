# REALYTICS — Frontend Architecture & File Documentation (v2)

## 1. Overview
The **REALYTICS** frontend is a zero-framework, security-hardened web application built with semantic HTML5, modular CSS3, and vanilla ES6+ JavaScript. It provides an enterprise interface for uploading, analyzing, and auditing AI-generated vs. human-created images, videos, and text.

### Key Architectural Pillars
* **Minimal Obsidian Slate Palette + Logo-Matched Gold Accent:** Deep obsidian slate surfaces in Dark Mode and crisp slate tints in Light Mode, paired with restrained champagne-gold (`#dfc15e` / `#9a7415`) harmonized with `logo.png`. Semantic colors remain strictly reserved for **Human / Confirm** (`#16a34a`) and **AI / Danger** (`#dc2626`).
* **Moderate Motion & Sliding Windows:** Re-enabled CSS animations and transitions with spring/expo easing tokens, `ResizeObserver`-powered sliding tab pills, smooth FAQ accordions, scroll-triggered reveals, animated count-ups, forensic scan-line feedback, radial SVG confidence rings, and right-side **sliding drawers** for both Recent Analyses and the Dashboard Forensic Inspector. Full `prefers-reduced-motion` support is preserved.
* **Unified Glass Header & Profile System:** Shared sticky glassmorphic header with live `/api/health` pulse indicator, SVG light/dark toggle, smooth page-transition progress bar, and origin-aware profile dropdown menu.
* **XSS & Content Security Hardening:** Strict CSP headers, zero `innerHTML` string interpolation (`el()` and `svgEl()` DOM builders using `textContent`), and anti-copy/anti-drag deterrents.

---

## 2. Directory & File Structure

```text
frontend/
├── styles.css              # Design tokens, glass header, sliding drawers, modals, toasts & responsive rules
├── micro-interactions.css  # Scroll reveals, tab pill glide, scan beam, score ring & FAQ accordion styles
├── micro-interactions.js   # Motion engine: ResizeObserver pill, IntersectionObserver reveals, count-up & hold-to-delete
├── app.js                  # Core UI engine: el()/svgEl(), unified header, route bar, auth sync & avatar uploader
├── homes.html              # Public landing page with animated demo switcher & FAQ accordion (/)
├── landing-page.js         # Demo tab switcher, KPI count-up trigger & accordion controller
├── home.html               # Media authentication analyzer workspace (/app)
├── analyze-page.js         # Dropzones, sliding history drawer, scan animation & confidence ring results
├── dashboard.html          # Authenticated audit dashboard & Forensic Inspector drawer (/dashboard)
├── dashboard-page.js       # Filtering, pagination, sliding forensic inspector, CSV export & hold-to-delete
├── login.html              # User sign-in page (/login)
├── register.html           # Registration & animated password strength meter (/register)
├── auth-page.js            # Client-side validation, button progress & auth API handlers
├── logo.png                # Brand emblem displayed in the unified header
└── vercel.json             # Clean URLs, rewrites & security headers
```

---

## 3. Notable Fixes & Upgrades from v1
* Removed the global `animation: none !important; transition: none !important;` override in `styles.css` so micro-interactions run cleanly.
* Restored missing `--slate-400`, `--slate-500`, `--slate-600`, and `--slate-700` CSS tokens referenced by `styles.css` and `auth-page.js`.
* Upgraded the analyzer **Recent Analyses** sidebar into a smooth slide-over window accessible on both desktop and mobile (`Esc` or backdrop click to close).
* Replaced abrupt inline table expansion on the dashboard with a smooth right-side **Forensic Inspector** sliding drawer featuring an animated confidence ring and live `/api/explain/<id>` loader.
* Added subtle route progress transitions, toast auto-dismiss progress bars, animated KPI count-ups, and `prefers-reduced-motion` accessibility compliance.
