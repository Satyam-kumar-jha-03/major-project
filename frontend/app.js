/**
 * REALYTICS — Core UI Engine
 * Unified glass header, SVG helpers, smooth navigation, profile menu,
 * DOM sanitization (zero innerHTML), and theme persistence.
 */
(function () {
    'use strict';

    const API_BASE = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost'
        ? 'http://127.0.0.1:5000'
        : 'https://major-project-3b49.onrender.com';

    const AVATAR_KEY = 'ry_avatar_img';
    const RATE_KEY = 'ry_avatar_uploads';
    const MAX_UPL = 10;
    const WINDOW_MS = 60 * 60 * 1000;

    function el(tag, attrs = {}, children = []) {
        const node = document.createElement(tag);
        for (const [key, val] of Object.entries(attrs)) {
            if (key === 'className') node.className = val;
            else if (key === 'textContent') node.textContent = val;
            else if (key === 'dataset') Object.assign(node.dataset, val);
            else if (key.startsWith('on') && typeof val === 'function') {
                node.addEventListener(key.slice(2).toLowerCase(), val);
            } else if (val !== null && val !== undefined) {
                node.setAttribute(key, String(val));
            }
        }
        for (const child of children) {
            if (typeof child === 'string') {
                node.appendChild(document.createTextNode(child));
            } else if (child instanceof Node) {
                node.appendChild(child);
            }
        }
        return node;
    }

    function svgEl(tag, attrs = {}, children = []) {
        const ns = 'http://www.w3.org/2000/svg';
        const node = document.createElementNS(ns, tag);
        for (const [key, val] of Object.entries(attrs)) {
            if (val !== null && val !== undefined) node.setAttribute(key, String(val));
        }
        for (const child of children) {
            if (child instanceof Node) node.appendChild(child);
        }
        return node;
    }

    function createThemeIcon(theme) {
        if (theme === 'light') {
            return svgEl('svg', { viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, [
                svgEl('path', { d: 'M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z' })
            ]);
        }
        return svgEl('svg', { viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, [
            svgEl('circle', { cx: '12', cy: '12', r: '4' }),
            svgEl('path', { d: 'M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41' })
        ]);
    }

    let toastTimer = null;
    function showToast(message, type = 'info') {
        const existing = document.querySelector('.toast');
        if (existing) existing.remove();
        clearTimeout(toastTimer);

        const cls = type === 'error' ? 'toast toast-error' : type === 'success' ? 'toast toast-success' : 'toast';
        const toast = el('div', { className: cls, role: 'status', textContent: String(message) });
        document.body.appendChild(toast);

        toastTimer = setTimeout(() => {
            toast.classList.add('is-leaving');
            setTimeout(() => toast.remove(), 220);
        }, 3000);
    }

    /* Smooth internal navigation bar */
    function initSmoothNavigation() {
        let bar = document.querySelector('.ry-route-bar');
        if (!bar) {
            bar = el('div', { className: 'ry-route-bar', 'aria-hidden': 'true' });
            document.body.prepend(bar);
        }
        document.addEventListener('click', (e) => {
            const link = e.target.closest('a[href]');
            if (!link || link.target === '_blank' || e.metaKey || e.ctrlKey || e.shiftKey) return;
            const href = link.getAttribute('href') || '';
            if (!href.startsWith('/') || href.startsWith('//') || href === window.location.pathname) return;
            e.preventDefault();
            bar.classList.add('is-active');
            document.body.classList.add('ry-page-leaving');
            window.setTimeout(() => { window.location.href = href; }, 140);
        });
    }

    /* Anti-copy hardening (keeps inputs & verifiable outputs selectable) */
    document.addEventListener('contextmenu', (e) => {
        if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
        e.preventDefault();
    });

    document.addEventListener('dragstart', (e) => {
        if (e.target.tagName === 'IMG') e.preventDefault();
    });

    document.addEventListener('copy', (e) => {
        const activeTag = document.activeElement?.tagName;
        if (['INPUT', 'TEXTAREA', 'SELECT'].includes(activeTag)) return;
        const selection = window.getSelection()?.toString() || '';
        if (!selection) e.preventDefault();
    });

    document.addEventListener('keydown', (e) => {
        const key = e.key.toLowerCase();
        const ctrl = e.ctrlKey || e.metaKey;
        const isFormField = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
        if (!isFormField && ctrl && ['u', 's', 'p', 'c', 'a'].includes(key)) {
            e.preventDefault();
        }
        if ((ctrl && e.shiftKey && ['i', 'j', 'c'].includes(key)) || e.key === 'F12') {
            e.preventDefault();
        }
    });

    function initTheme() {
        const saved = localStorage.getItem('theme') || 'dark';
        document.body.setAttribute('data-theme', saved);
    }

    function toggleTheme(btn) {
        const current = document.body.getAttribute('data-theme') || 'dark';
        const next = current === 'dark' ? 'light' : 'dark';
        document.body.setAttribute('data-theme', next);
        localStorage.setItem('theme', next);
        if (btn) {
            btn.replaceChildren(
                createThemeIcon(next),
                el('span', { textContent: next === 'light' ? 'Dark' : 'Light' })
            );
        }
    }

    function checkRateLimit() {
        const now = Date.now();
        let log = [];
        try {
            log = JSON.parse(localStorage.getItem(RATE_KEY) || '[]');
            if (!Array.isArray(log)) log = [];
        } catch (_) {
            log = [];
        }
        log = log.filter((ts) => typeof ts === 'number' && now - ts < WINDOW_MS);
        const allowed = log.length < MAX_UPL;
        const retryAfterMs = allowed ? 0 : WINDOW_MS - (now - log[0]);
        return { allowed, remaining: MAX_UPL - log.length, retryAfterMs, log };
    }

    function applySavedAvatar() {
        const saved = localStorage.getItem(AVATAR_KEY);
        if (!saved || !saved.startsWith('data:image/')) return;
        ['userAvatar', 'userAvatarLg'].forEach((id) => {
            const node = document.getElementById(id);
            if (node) {
                node.style.backgroundImage = `url("${saved.replace(/"/g, '')}")`;
                node.style.color = 'transparent';
            }
        });
    }

    function triggerAvatarUpload() {
        const { allowed, retryAfterMs, log } = checkRateLimit();
        if (!allowed) {
            const mins = Math.ceil(retryAfterMs / 60000);
            showToast(`Rate limit reached. Try again in ${mins} min.`, 'error');
            return;
        }
        const input = el('input', { type: 'file', accept: 'image/png,image/jpeg,image/webp' });
        input.addEventListener('change', () => {
            const file = input.files?.[0];
            if (!file) return;
            if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
                showToast('Only PNG, JPEG, or WebP images are allowed.', 'error');
                return;
            }
            if (file.size > 2 * 1024 * 1024) {
                showToast('Image must be under 2 MB.', 'error');
                return;
            }
            const reader = new FileReader();
            reader.onload = (ev) => {
                const dataUrl = String(ev.target?.result || '');
                if (!dataUrl.startsWith('data:image/')) return;
                localStorage.setItem(AVATAR_KEY, dataUrl);
                log.push(Date.now());
                localStorage.setItem(RATE_KEY, JSON.stringify(log));
                applySavedAvatar();
                const rateLbl = document.getElementById('avatarRateLabel');
                if (rateLbl) rateLbl.textContent = `${checkRateLimit().remaining} left`;
                showToast('Profile photo updated.', 'success');
            };
            reader.readAsDataURL(file);
        });
        input.click();
    }

    function renderUnifiedHeader(options = {}) {
        const mount = document.getElementById('appHeader');
        if (!mount) return;

        const path = window.location.pathname;
        const currentTheme = document.body.getAttribute('data-theme') || 'dark';

        const brandSubtitle = options.showSubtitle
            ? [el('span', { className: 'logo-subtext', textContent: 'Content Authentication' })]
            : [];

        const logoLink = el('a', { href: '/', className: 'logo-link' }, [
            el('img', { src: '/logo.png', alt: 'REALYTICS Logo', className: 'logo-image' }),
            el('div', { className: 'logo-text' }, ['REALYTICS', ...brandSubtitle])
        ]);

        const navItems = [
            { label: 'Overview', href: '/' },
            { label: 'Analyze', href: '/app' },
            { label: 'Dashboard', href: '/dashboard' }
        ];

        const nav = el('nav', { className: 'main-nav', 'aria-label': 'Primary Navigation' },
            navItems.map((item) => {
                const isActive =
                    path === item.href ||
                    (item.href === '/' && path.endsWith('homes.html')) ||
                    (item.href === '/app' && path.endsWith('home.html')) ||
                    (item.href === '/dashboard' && path.endsWith('dashboard.html'));
                return el('a', {
                    href: item.href,
                    className: isActive ? 'nav-link active' : 'nav-link',
                    textContent: item.label
                });
            })
        );

        const headerLeftChildren = [];
        if (options.onToggleSidebar) {
            headerLeftChildren.push(
                el('button', {
                    type: 'button',
                    className: 'btn btn-outline btn-sm',
                    id: 'sidebarToggleBtn',
                    title: 'Toggle recent history panel',
                    onClick: options.onToggleSidebar
                }, [
                    svgEl('svg', { width: '14', height: '14', viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, [
                        svgEl('rect', { x: '3', y: '3', width: '18', height: '18', rx: '2' }),
                        svgEl('line', { x1: '15', y1: '3', x2: '15', y2: '21' })
                    ]),
                    el('span', { textContent: 'History' })
                ])
            );
        }
        headerLeftChildren.push(logoLink, nav);

        const modelStatus = el('div', { id: 'modelStatus', className: 'model-status' }, [
            el('span', { className: 'status-dot' }),
            el('span', { id: 'modelStatusText', textContent: 'Checking...' })
        ]);

        const themeBtn = el('button', {
            type: 'button',
            className: 'theme-toggle',
            id: 'themeToggle',
            'aria-label': 'Toggle theme',
            onClick: function () { toggleTheme(this); }
        }, [
            createThemeIcon(currentTheme),
            el('span', { textContent: currentTheme === 'light' ? 'Dark' : 'Light' })
        ]);

        const notLoggedInDiv = el('div', { id: 'notLoggedIn', style: 'display: flex; gap: 8px;' }, [
            el('a', { href: '/login', className: 'btn btn-outline btn-sm', textContent: 'Sign In' }),
            el('a', { href: '/register', className: 'btn btn-primary btn-sm', textContent: 'Get Started' })
        ]);

        const dropdownEl = el('div', { className: 'profile-dropdown', id: 'profileDropdown' }, [
            el('div', { className: 'dropdown-header' }, [
                el('div', { className: 'dropdown-avatar-lg', id: 'userAvatarLg', textContent: 'U' }),
                el('div', { className: 'dropdown-user-info' }, [
                    el('div', { className: 'dropdown-user-name', id: 'userNameDisplay', textContent: 'User' }),
                    el('div', { className: 'dropdown-user-email', id: 'userEmailDisplay', textContent: 'user@example.com' })
                ])
            ]),
            el('div', { className: 'dropdown-nav' }, [
                el('a', { href: '/dashboard', className: 'dropdown-item', textContent: 'Dashboard' }),
                el('a', { href: '/app', className: 'dropdown-item', textContent: 'New Analysis' }),
                el('button', {
                    type: 'button',
                    className: 'dropdown-item',
                    onClick: (e) => {
                        e.stopPropagation();
                        triggerAvatarUpload();
                    }
                }, [
                    el('span', { textContent: 'Change Photo' }),
                    el('span', {
                        id: 'avatarRateLabel',
                        style: 'font-size: 11px; color: var(--text-muted);',
                        textContent: `${checkRateLimit().remaining} left`
                    })
                ]),
                el('div', { className: 'dropdown-divider' }),
                el('button', {
                    type: 'button',
                    className: 'dropdown-item danger',
                    id: 'logoutBtn',
                    textContent: 'Sign Out',
                    onClick: () => {
                        localStorage.removeItem('realytics_token');
                        showToast('Signed out.');
                        setTimeout(() => { window.location.href = '/'; }, 380);
                    }
                })
            ])
        ]);

        const profileSection = el('div', { id: 'loggedIn', className: 'profile-section', style: 'display: none;' }, [
            el('button', {
                type: 'button',
                className: 'profile-btn',
                id: 'profileBtn',
                'aria-expanded': 'false',
                onClick: (e) => {
                    e.stopPropagation();
                    window.RealyticsMotion?.setMenuOriginFromEvent(e.currentTarget, dropdownEl, e);
                    const open = profileSection.classList.toggle('active');
                    e.currentTarget.setAttribute('aria-expanded', String(open));
                }
            }, [
                el('div', { className: 'profile-avatar', id: 'userAvatar', textContent: 'U' }),
                el('span', { className: 'profile-name', id: 'userName', textContent: 'User' }),
                el('span', { className: 'profile-chevron', textContent: '▼' })
            ]),
            dropdownEl
        ]);

        document.addEventListener('click', () => {
            profileSection.classList.remove('active');
            const btn = document.getElementById('profileBtn');
            if (btn) btn.setAttribute('aria-expanded', 'false');
        });

        const header = el('header', { className: 'site-header' }, [
            el('div', { className: 'header-inner' }, [
                el('div', { className: 'header-left' }, headerLeftChildren),
                el('div', { className: 'header-right' }, [
                    modelStatus,
                    themeBtn,
                    notLoggedInDiv,
                    profileSection
                ])
            ])
        ]);

        mount.replaceChildren(header);
        window.RealyticsMotion?.bindToggleSquash(mount);
        window.RealyticsMotion?.bindMagneticButtons(mount);
        initSmoothNavigation();
        checkModelStatus();
    }

    async function checkModelStatus() {
        const statusDiv = document.getElementById('modelStatus');
        const statusText = document.getElementById('modelStatusText');
        if (!statusDiv || !statusText) return;

        try {
            const res = await fetch(`${API_BASE}/api/health`, { credentials: 'same-origin' });
            const data = await res.json();
            if (data.model?.status === 'online') {
                statusDiv.className = 'model-status online';
                statusText.textContent = 'Model Online';
            } else if (data.model?.status === 'demo_mode') {
                statusDiv.className = 'model-status demo';
                statusText.textContent = 'Demo Mode';
            } else {
                statusDiv.className = 'model-status offline';
                statusText.textContent = 'Model Offline';
            }
        } catch (_) {
            statusDiv.className = 'model-status offline';
            statusText.textContent = 'Offline';
        }
    }

    async function syncUserSession({ requireAuth = false } = {}) {
        try {
            const token = localStorage.getItem('realytics_token');
            const headers = token ? { 'Authorization': `Bearer ${token}` } : {};
            const res = await fetch(`${API_BASE}/api/me`, { headers });
            if (!res.ok) {
                if (requireAuth) { window.location.href = '/login'; return null; }
                return null;
            }
            const data = await res.json();
            if (!data.success || !data.user) {
                if (requireAuth) window.location.href = '/login';
                return null;
            }

            const email = String(data.user.email || '');
            const initial = (email.charAt(0) || 'U').toUpperCase();
            const displayName = email.split('@')[0] || 'User';

            const notLoggedIn = document.getElementById('notLoggedIn');
            const loggedIn = document.getElementById('loggedIn');
            if (notLoggedIn) notLoggedIn.style.display = 'none';
            if (loggedIn) loggedIn.style.display = 'block';

            const setSafeText = (id, text) => {
                const node = document.getElementById(id);
                if (node) node.textContent = text;
            };

            setSafeText('userAvatar', initial);
            setSafeText('userAvatarLg', initial);
            setSafeText('userName', displayName);
            setSafeText('userNameDisplay', displayName);
            setSafeText('userEmailDisplay', email);
            applySavedAvatar();
            return data.user;
        } catch (_) {
            if (requireAuth) window.location.href = '/login';
            return null;
        }
    }

    initTheme();

    window.RealyticsUI = {
        el,
        svgEl,
        showToast,
        renderUnifiedHeader,
        syncUserSession,
        toggleTheme
    };
})();
