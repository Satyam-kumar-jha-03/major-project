/**
 * REALYTICS — Motion & Micro-Interaction Engine
 * Clean, moderate, accessible animations with prefers-reduced-motion support.
 */
(function () {
    'use strict';

    const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    /* 1. Toggle squash */
    function bindToggleSquash(root = document) {
        root.querySelectorAll('#themeToggle, .row-checkbox, #selectAllRows, #rememberMe').forEach((el) => {
            if (el.dataset.rySquashBound) return;
            el.dataset.rySquashBound = '1';
            el.classList.add('ry-squash-target');
            const pulse = () => {
                if (reducedMotion()) return;
                el.classList.remove('is-squashing');
                void el.offsetWidth;
                el.classList.add('is-squashing');
                window.setTimeout(() => el.classList.remove('is-squashing'), 190);
            };
            el.addEventListener('pointerdown', pulse);
            el.addEventListener('change', pulse);
        });
    }

    /* 2. Hold-to-delete */
    function bindHoldToDelete(button, { durationMs = 850, labelIdle, onComplete } = {}) {
        if (!button || button.dataset.ryHoldBound) return;
        button.dataset.ryHoldBound = '1';
        button.classList.add('ry-hold-btn');

        let rafId = null;
        let startTime = 0;
        let completed = false;
        const baseLabel = labelIdle || button.textContent;

        const reset = () => {
            cancelAnimationFrame(rafId);
            rafId = null;
            startTime = 0;
            button.classList.remove('is-holding');
            button.style.setProperty('--hold-progress', '0');
            if (!completed) button.textContent = baseLabel;
        };

        const tick = (now) => {
            if (!startTime) startTime = now;
            const progress = Math.min(1, (now - startTime) / durationMs);
            button.style.setProperty('--hold-progress', progress.toFixed(3));
            button.textContent = `Hold (${Math.ceil((1 - progress) * (durationMs / 1000) * 10) / 10}s)`;
            if (progress >= 1) {
                completed = true;
                reset();
                onComplete?.();
                window.setTimeout(() => { completed = false; }, 250);
                return;
            }
            rafId = requestAnimationFrame(tick);
        };

        button.addEventListener('pointerdown', (e) => {
            if (e.button !== 0 || button.disabled) return;
            if (reducedMotion()) { onComplete?.(); return; }
            completed = false;
            button.classList.add('is-holding');
            rafId = requestAnimationFrame(tick);
        });
        ['pointerup', 'pointerleave', 'pointercancel'].forEach((evt) => {
            button.addEventListener(evt, reset);
        });
    }

    /* 3. Subtle magnetic buttons */
    function bindMagneticButtons(root = document, strength = 0.14) {
        if (reducedMotion()) return;
        root.querySelectorAll('.btn-primary, .btn-confirm, #analyzeTextBtn, #loginBtn, #registerBtn').forEach((btn) => {
            if (btn.dataset.ryMagBound) return;
            btn.dataset.ryMagBound = '1';
            btn.classList.add('ry-magnetic');

            btn.addEventListener('pointermove', (e) => {
                const rect = btn.getBoundingClientRect();
                const dx = (e.clientX - (rect.left + rect.width / 2)) * strength;
                const dy = (e.clientY - (rect.top + rect.height / 2)) * strength;
                btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
            });
            btn.addEventListener('pointerleave', () => {
                btn.style.transform = '';
            });
        });
    }

    /* 4. Sliding Tab Pill Glide with ResizeObserver */
    function initTabPillGlide(containerSelector, btnSelector) {
        const container = document.querySelector(containerSelector);
        if (!container) return;

        let pill = container.querySelector('.ry-tab-pill');
        if (!pill) {
            pill = document.createElement('div');
            pill.className = 'ry-tab-pill';
            pill.setAttribute('aria-hidden', 'true');
            container.prepend(pill);
        }

        const sync = () => {
            const active = container.querySelector(`${btnSelector}.active`);
            if (!active) return;
            const cRect = container.getBoundingClientRect();
            const aRect = active.getBoundingClientRect();
            pill.style.setProperty('--pill-x', `${(aRect.left - cRect.left).toFixed(1)}px`);
            pill.style.setProperty('--pill-y', `${(aRect.top - cRect.top).toFixed(1)}px`);
            pill.style.setProperty('--pill-w', `${aRect.width.toFixed(1)}px`);
            pill.style.height = `${aRect.height.toFixed(1)}px`;
        };

        sync();
        requestAnimationFrame(sync);
        container.addEventListener('click', () => requestAnimationFrame(sync));
        window.addEventListener('resize', sync, { passive: true });
        if (typeof ResizeObserver !== 'undefined') {
            const ro = new ResizeObserver(() => requestAnimationFrame(sync));
            ro.observe(container);
        }
        return sync;
    }

    /* 5. Skeleton handoff */
    function renderSkeletonRows(targetEl, count = 3, height = 56) {
        if (!targetEl) return;
        const frag = document.createDocumentFragment();
        for (let i = 0; i < count; i++) {
            const bar = document.createElement('div');
            bar.className = 'ry-skeleton';
            bar.style.height = `${height}px`;
            bar.style.marginBottom = '10px';
            frag.appendChild(bar);
        }
        targetEl.replaceChildren(frag);
    }

    function handoffContent(targetEl, nodes) {
        if (!targetEl) return;
        const arr = Array.isArray(nodes) ? nodes : [nodes];
        arr.forEach((n, idx) => {
            if (n?.classList) {
                n.classList.add('ry-handoff-enter');
                if (idx < 6) n.style.animationDelay = `${idx * 35}ms`;
            }
        });
        targetEl.replaceChildren(...arr);
    }

    /* 6. Button to progress */
    function setButtonProgress(button, progress, label) {
        if (!button) return;
        button.classList.add('ry-btn-progress');
        const clamped = Math.max(0, Math.min(1, Number(progress) || 0));
        button.style.setProperty('--btn-progress', String(clamped));
        if (label) button.textContent = label;
    }

    function clearButtonProgress(button, label) {
        if (!button) return;
        button.classList.remove('ry-btn-progress');
        button.style.removeProperty('--btn-progress');
        if (label) button.textContent = label;
    }

    /* 7. Origin-aware menu */
    function setMenuOriginFromEvent(triggerEl, dropdownEl, event) {
        if (!triggerEl || !dropdownEl) return;
        const rect = triggerEl.getBoundingClientRect();
        const x = event?.clientX ? ((event.clientX - rect.left) / Math.max(1, rect.width)) * 100 : 85;
        const y = event?.clientY ? ((event.clientY - rect.top) / Math.max(1, rect.height)) * 100 : 0;
        dropdownEl.style.setProperty('--menu-origin-x', `${Math.max(0, Math.min(100, x)).toFixed(1)}%`);
        dropdownEl.style.setProperty('--menu-origin-y', `${Math.max(0, Math.min(100, y)).toFixed(1)}%`);
    }

    /* 8. Search expand */
    function bindSearchExpand(barSelector = '.filters-bar', inputId = 'searchInput') {
        const bar = document.querySelector(barSelector);
        const input = document.getElementById(inputId);
        if (!bar || !input || input.dataset.ryExpandBound) return;
        input.dataset.ryExpandBound = '1';

        const update = () => {
            const active = document.activeElement === input || input.value.trim().length > 0;
            bar.classList.toggle('is-search-expanded', active);
        };
        input.addEventListener('focus', update);
        input.addEventListener('blur', update);
        input.addEventListener('input', update);
    }

    /* 9. Scroll-triggered reveals */
    function initScrollReveals(root = document) {
        const els = root.querySelectorAll('.ry-reveal');
        if (!els.length) return;
        if (reducedMotion() || typeof IntersectionObserver === 'undefined') {
            els.forEach((e) => e.classList.add('is-visible'));
            return;
        }
        const io = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('is-visible');
                    io.unobserve(entry.target);
                }
            });
        }, { threshold: 0.12, rootMargin: '0px 0px -30px 0px' });
        els.forEach((e) => io.observe(e));
    }

    /* 10. Animated number count-up */
    function animateCountUp(el, target, { duration = 850, decimals = 0, prefix = '', suffix = '', useCommas = true } = {}) {
        if (!el) return;
        const format = (val) => {
            const fixed = decimals > 0 ? val.toFixed(decimals) : String(Math.round(val));
            const num = useCommas ? Number(fixed).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) : fixed;
            return `${prefix}${num}${suffix}`;
        };
        if (reducedMotion() || Number.isNaN(target)) {
            el.textContent = format(target);
            return;
        }
        let start = null;
        const step = (ts) => {
            if (!start) start = ts;
            const p = Math.min(1, (ts - start) / duration);
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = format(target * eased);
            if (p < 1) requestAnimationFrame(step);
            else el.textContent = format(target);
        };
        requestAnimationFrame(step);
    }

    /* 11. Panel entrance replay */
    function animatePanel(el) {
        if (!el || reducedMotion()) return;
        el.classList.remove('ry-panel-enter');
        void el.offsetWidth;
        el.classList.add('ry-panel-enter');
    }

    window.RealyticsMotion = {
        bindToggleSquash,
        bindHoldToDelete,
        bindMagneticButtons,
        initTabPillGlide,
        renderSkeletonRows,
        handoffContent,
        setButtonProgress,
        clearButtonProgress,
        setMenuOriginFromEvent,
        bindSearchExpand,
        initScrollReveals,
        animateCountUp,
        animatePanel
    };
})();
