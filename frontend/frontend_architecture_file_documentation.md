# REALYTICS — Frontend Architecture & File Documentation

## 1. Overview
The **REALYTICS** frontend is a zero-framework, security-hardened web application built with semantic HTML5, modular CSS3, and vanilla ES6+ JavaScript. It provides an enterprise interface for uploading, analyzing, and auditing AI-generated vs. human-created images, videos, and text.

### Key Architectural Pillars
* **Monochromatic Enterprise Slate Palette:** Uses pure shades of Slate (`#06090f`–`#2f4162`) in Dark Mode and pure tints of Slate (`#f7f9fc`–`#a5b8d4`) in Light Mode. Semantic colors are strictly reserved for **Proceed/Confirm** (`#16a34a`) and **Cancel/Danger** (`#dc2626`) actions.
* **Zero Animations:** All CSS transitions and keyframe animations are disabled for a static, high-contrast, distraction-free enterprise experience.
* **Unified Navigation & Profile System:** A single shared header, navigation bar, live model status indicator, and profile dropdown menu are dynamically mounted across all pages.
* **XSS & Content Security Hardening:** Enforces strict Content Security Policy (CSP) headers, eliminates unsafe `innerHTML` string interpolation in favor of safe DOM construction (`textContent`), and applies anti-copy/anti-drag deterrents.

---

## 2. Directory & File Structure

```text
frontend/
├── styles.css           # Global design tokens, theme shades/tints, unified components & responsive rules
├── app.js               # Core UI engine: DOM builder, unified header, auth sync, avatar uploader & anti-copy
├── homes.html           # Public landing & product overview page
├── landing-page.js      # Interactive demo switcher and FAQ controller for homes.html
├── home.html            # Main media authentication analyzer workspace (/app)
├── analyze-page.js      # File dropzones, media previewer, API submission & history sidebar for home.html
├── dashboard.html       # Authenticated audit dashboard & record management (/dashboard)
├── dashboard-page.js    # Filtering, pagination, forensic explanations, CSV export & bulk delete logic
├── login.html           # User sign-in page (/login)
├── register.html        # New user registration & password strength meter page (/register)
├── auth-page.js         # Client-side validation and authentication API handlers for login & register
└── logo.png             # Brand emblem displayed in the unified header
```

---

## 3. Detailed File Reference

### 3.1 Core Shared Assets

#### `styles.css`
Defines the global visual system shared across all HTML pages:
* **Theme Variables (`:root` & `[data-theme="light"]`):** Maps `--shade-*` tokens for Dark Mode and `--tint-*` tokens for Light Mode to semantic surface, border, and typography variables (`--bg-primary`, `--bg-secondary`, `--text-primary`, etc.).
* **Anti-Copy Rules:** Applies `user-select: none` globally while re-enabling text selection (`user-select: text`) on inputs, textareas, and verifiable output containers (`.selectable-output`). Blocks WebKit image dragging (`-webkit-user-drag: none`).
* **Unified Header & Profile Menu:** Styles `.site-header`, `.main-nav`, `.model-status` pills (`online`, `demo`, `offline`), `.theme-toggle`, and `.profile-dropdown`.
* **Standardized Components:**
  * **Buttons:** `.btn`, `.btn-primary`, `.btn-outline`, `.btn-confirm` (green), `.btn-cancel` / `.btn-cancel-solid` (red).
  * **Badges:** `.badge`, `.badge.ai`, and `.badge.human` with a uniform `min-width: 72px` so classification pills align identically.
  * **Tables, Modals & Toasts:** Consistent borders, padding, modal overlays (`.modal`), and fixed bottom-right notifications (`.toast`).
* **Responsive Breakpoints:** Adapts header layout and container padding for viewports $\le 768\text{px}$.

#### `app.js`
Exposes the global `window.RealyticsUI` namespace and initializes core cross-page behaviors:
* **`el(tag, attrs, children)`:** Safe DOM creation helper that binds attributes, event listeners, and text nodes via `textContent` / `document.createTextNode()`, preventing XSS injection.
* **`showToast(message, type)`:** Renders non-blocking status notifications (`info`, `success`, `error`).
* **Anti-Copy & Inspection Deterrents:** Blocks `contextmenu` outside form fields, prevents `dragstart` on `<img>` elements, and intercepts `Ctrl/Cmd + U/S/P/C/A` and DevTools shortcuts (`F12`, `Ctrl+Shift+I/J/C`) outside active inputs.
* **Theme Engine (`initTheme`, `toggleTheme`):** Persists the user's `dark` or `light` preference in `localStorage`.
* **Avatar Uploader & Rate Limiter:** Allows authenticated users to upload a PNG, JPEG, or WebP avatar ($\le 2\text{MB}$), stores the data URL in `localStorage` (`ry_avatar_img`), and enforces a sliding-window limit of 10 uploads per hour (`ry_avatar_uploads`).
* **`renderUnifiedHeader(options)`:** Dynamically mounts the top navigation bar (`Overview`, `Analyze`, `Dashboard`), live `/api/health` status indicator, theme switcher, and authentication/profile controls into `#appHeader`.
* **`syncUserSession({ requireAuth })`:** Queries `/api/me` to populate user initials, display name, and email in the profile dropdown, or redirects unauthenticated visitors to `/login` on protected routes.

---

### 3.2 Pages & Page-Specific Scripts

#### `homes.html` & `landing-page.js` (Route: `/`)
The public entry page introducing the platform:
* **Hero Section:** Displays the enterprise value proposition, compliance indicators (`SOC 2 Type II`, `GDPR Compliant`, `96% Benchmark Accuracy`), and primary call-to-action buttons.
* **Interactive Preview Card (`#demoArea`):** Managed by `landing-page.js` to switch between **Image**, **Video**, and **Text** preview tabs and route visitors to `/app` (if signed in) or `/register` (if unauthenticated).
* **Benchmark Metrics & FAQ:** Displays static platform performance metrics and an expandable Frequently Asked Questions accordion.

#### `home.html` & `analyze-page.js` (Route: `/app`)
The full-viewport media authentication workspace:
* **Two-Column Full-Bleed Layout (`.workspace-shell`):** Pairs the main analysis workspace (`1fr`) with a docked `340px` **Recent Analyses** sidebar (`#sidebar`).
* **Mobile Drawer:** On screens $\le 860\text{px}$, the sidebar converts into a slide-over drawer controlled by the header's `History` button and `#drawerBackdrop`.
* **Media Input Tabs:** Supports drag-and-drop or click-to-browse uploads for **Images** (`JPG`, `PNG`, `WebP` $\le 16\text{MB}$), **Videos** (`MP4`, `AVI`, `MOV` $\le 100\text{MB}$), and **Text** (`Ctrl+Enter` keyboard shortcut supported).
* **Live Media Preview & Results (`analyze-page.js`):** Renders local previews via `URL.createObjectURL()`, submits `FormData` to `POST /api/analyze`, tracks anonymous free-trial remaining counts (`GET /api/check_trial`), and renders the classification badge, confidence progress bar, and clipboard copy/reset controls.

#### `dashboard.html` & `dashboard-page.js` (Route: `/dashboard`)
The authenticated audit log and history management console:
* **Route Protection:** Calls `syncUserSession({ requireAuth: true })` on load, redirecting unauthenticated users to `/login`.
* **Summary Metric Cards (`#statsCards`):** Dynamically calculates and displays **Total Analyses**, **AI Detected**, **Avg Confidence**, and **Majority Classification** from `GET /api/history`.
* **Multi-Criteria Filtering:** Filters records client-side by media type (`image`, `video`, `text`), classification (`ai`, `human`), date range (`startDate` to `endDate`), and filename search query.
* **Paginated Audit Table & Expandable Forensics:** Renders 10 records per page with expandable rows that fetch and display AI-generated forensic explanations (`GET /api/explain/<id>`).
* **Bulk Operations & Confirmation Modal:** Supports multi-row selection for CSV export (with proper CSV field escaping) and single/bulk record deletion (`DELETE /api/delete/<id>`) guarded by a custom confirmation modal (`#deleteModal`).

#### `login.html`, `register.html` & `auth-page.js` (Routes: `/login`, `/register`)
Authentication entry pages sharing a centered card layout and unified header:
* **`login.html`:** Collects work email, password, and session persistence preference (`rememberMe`), submitting credentials to `POST /api/login`.
* **`register.html`:** Collects email and password with a real-time 4-segment password strength indicator (`#strengthBar1`–`4`) evaluating length ($\ge 8$ chars), mixed case, digits, and special characters before submitting to `POST /api/register`.

---

## 4. Security & CSP Summary

| Security Control | Implementation Details |
| :--- | :--- |
| **Content Security Policy (CSP)** | Every HTML file includes a `<meta http-equiv="Content-Security-Policy">` tag restricting `default-src`, `script-src`, `connect-src`, and `base-uri` to `'self'`, blocking inline `<script>` execution and framing (`frame-ancestors 'none'`). |
| **XSS Prevention** | Zero `innerHTML` usage across all JavaScript files. User-supplied filenames, emails, and API explanations are bound exclusively via `.textContent` and `document.createTextNode()`. |
| **Client-Side File Validation** | Dropzones verify MIME type prefixes (`image/`, `video/`) prior to upload, and avatar uploads restrict file types to `image/png`, `image/jpeg`, and `image/webp` under 2 MB. |
| **Credentialed Fetch Requests** | All API calls explicitly pass `credentials: 'same-origin'` so session cookies are never leaked cross-origin. |
| **Anti-Copy & UI Protection** | Blocks right-click context menus, image dragging, text selection on static UI elements, and source-inspection keyboard shortcuts. |