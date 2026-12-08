/**
 * REALYTICS — Unified Header, Profile Menu, DOM Sanitization & Anti-Copy Protection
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

    /* ==========================================================================
       1. Strict DOM Helper & Sanitization Utilities
       ========================================================================== */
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

    function showToast(message, type = 'info') {
        const existing = document.querySelector('.toast');
        if (existing) existing.remove();
        const cls = type === 'error' ? 'toast toast-error' : type === 'success' ? 'toast toast-success' : 'toast';
        const toast = el('div', { className: cls, textContent: String(message) });
        document.body.appendChild(toast);
        setTimeout(() => toast.remove(), 3200);
    }

    /* ==========================================================================
       2. Anti-Copy & Context Protection
       ========================================================================== */
    document.addEventListener('contextmenu', (e) => {
        if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
        e.preventDefault();
    });

    document.addEventListener('dragstart', (e) => {
        if (e.target.tagName === 'IMG') {
            e.preventDefault();
        }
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

    /* ==========================================================================
       3. Theme Management
       ========================================================================== */
    function initTheme() {
        const saved = localStorage.getItem('theme') || 'dark';
        document.body.setAttribute('data-theme', saved);
    }

    function toggleTheme(btn) {
        const current = document.body.getAttribute('data-theme');
        const next = current === 'dark' ? 'light' : 'dark';
        document.body.setAttribute('data-theme', next);
        localStorage.setItem('theme', next);
        if (btn) btn.textContent = next === 'light' ? 'Dark Mode' : 'Light Mode';
    }

    /* ==========================================================================
       4. Avatar Upload & Rate Limiter
       ========================================================================== */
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

        const input = el('input', {
            type: 'file',
            accept: 'image/png,image/jpeg,image/webp'
        });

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

    /* ==========================================================================
       5. Unified Header & Profile Dropdown Renderer
       ========================================================================== */
    function renderUnifiedHeader(options = {}) {
        const mount = document.getElementById('appHeader');
        if (!mount) return;

        const path = window.location.pathname;
        const currentTheme = document.body.getAttribute('data-theme') || 'dark';

        const brandSubtitle = options.showSubtitle
            ? [el('span', { className: 'logo-subtext', textContent: 'Enterprise Content Authentication' })]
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
                const isActive = path === item.href || (item.href === '/app' && path.endsWith('home.html')) || (item.href === '/dashboard' && path.endsWith('dashboard.html'));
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
                    textContent: 'History',
                    onClick: options.onToggleSidebar
                })
            );
        }
        headerLeftChildren.push(logoLink, nav);

        const statusDot = el('span', { className: 'status-dot' });
        const statusText = el('span', { id: 'modelStatusText', textContent: 'Checking...' });
        const modelStatus = el('div', { id: 'modelStatus', className: 'model-status' }, [statusDot, statusText]);

        const themeBtn = el('button', {
            type: 'button',
            className: 'theme-toggle',
            id: 'themeToggle',
            textContent: currentTheme === 'light' ? 'Dark Mode' : 'Light Mode',
            onClick: function () { toggleTheme(this); }
        });

        // Auth Controls Container
        const notLoggedInDiv = el('div', { id: 'notLoggedIn', style: 'display: flex; gap: 8px;' }, [
            el('a', { href: '/login', className: 'btn btn-outline btn-sm', textContent: 'Sign In' }),
            el('a', { href: '/register', className: 'btn btn-primary btn-sm', textContent: 'Get Started' })
        ]);

        const profileSection = el('div', { id: 'loggedIn', className: 'profile-section', style: 'display: none;' }, [
            el('button', {
                type: 'button',
                className: 'profile-btn',
                id: 'profileBtn',
                'aria-expanded': 'false',
                onClick: (e) => {
                    e.stopPropagation();
                    const open = profileSection.classList.toggle('active');
                    e.currentTarget.setAttribute('aria-expanded', String(open));
                }
            }, [
                el('div', { className: 'profile-avatar', id: 'userAvatar', textContent: 'U' }),
                el('span', { className: 'profile-name', id: 'userName', textContent: 'User' }),
                el('span', { className: 'profile-chevron', textContent: '▼' })
            ]),
            el('div', { className: 'profile-dropdown', id: 'profileDropdown' }, [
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
                        onClick: async () => {
                            localStorage.removeItem('realytics_token');
                            showToast('Signed out.');
                            setTimeout(() => { window.location.href = '/'; }, 400);
                        }
                    })
                ])
            ])
        ]);

        document.addEventListener('click', () => {
            profileSection.classList.remove('active');
            const btn = document.getElementById('profileBtn');
            if (btn) btn.setAttribute('aria-expanded', 'false');
        });

        const headerRight = el('div', { className: 'header-right' }, [
            modelStatus,
            themeBtn,
            notLoggedInDiv,
            profileSection
        ]);

        const header = el('header', { className: 'site-header' }, [
            el('div', { className: 'header-inner' }, [
                el('div', { className: 'header-left' }, headerLeftChildren),
                headerRight
            ])
        ]);

        mount.replaceChildren(header);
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
                if (requireAuth) {
                    window.location.href = '/login';
                    return null;
                }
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
        showToast,
        renderUnifiedHeader,
        syncUserSession,
        toggleTheme
    };
})();
