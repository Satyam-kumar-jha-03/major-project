(function () {
    'use strict';

    const { el, svgEl, showToast, renderUnifiedHeader, syncUserSession } = window.RealyticsUI;
    const motion = window.RealyticsMotion;
    let currentUser = null;

    renderUnifiedHeader({ showSubtitle: true });

    function routeToApp() {
        if (currentUser) {
            showToast('Opening analysis workspace...');
            setTimeout(() => { window.location.href = '/app'; }, 380);
        } else {
            showToast('Create a free account to run analysis.');
            setTimeout(() => { window.location.href = '/register'; }, 620);
        }
    }

    function makeUploadIcon(isVideo) {
        if (isVideo) {
            return svgEl('svg', { width: '20', height: '20', viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, [
                svgEl('polygon', { points: '23 7 16 12 23 17 23 7' }),
                svgEl('rect', { x: '1', y: '5', width: '15', height: '14', rx: '2', ry: '2' })
            ]);
        }
        return svgEl('svg', { width: '20', height: '20', viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, [
            svgEl('rect', { x: '3', y: '3', width: '18', height: '18', rx: '2', ry: '2' }),
            svgEl('circle', { cx: '8.5', cy: '8.5', r: '1.5' }),
            svgEl('polyline', { points: '21 15 16 10 5 21' })
        ]);
    }

    function renderDemoTab(type) {
        const area = document.getElementById('demoArea');
        if (!area) return;

        if (type === 'text') {
            const wrap = el('div', { className: 'ry-panel-enter' }, [
                el('textarea', { rows: '5', placeholder: 'Paste sample text to verify...' }),
                el('button', {
                    type: 'button',
                    className: 'btn btn-confirm',
                    style: 'margin-top: 12px; width: 100%;',
                    textContent: 'Proceed to Analyze Text',
                    onClick: routeToApp
                })
            ]);
            area.replaceChildren(wrap);
            motion?.bindMagneticButtons(area);
            return;
        }

        const isVideo = type === 'video';
        const input = el('input', {
            type: 'file',
            accept: isVideo ? 'video/*' : 'image/*',
            style: 'display: none;',
            onChange: () => routeToApp()
        });

        const drop = el('div', {
            className: 'demo-upload ry-panel-enter',
            onClick: () => input.click(),
            onDragover: (e) => e.preventDefault(),
            onDrop: (e) => { e.preventDefault(); routeToApp(); }
        }, [
            el('div', { className: 'demo-upload-icon' }, [makeUploadIcon(isVideo)]),
            el('p', {
                style: 'font-weight: 600; font-size: 14px; color: var(--text-primary);',
                textContent: isVideo ? 'Drop a video here or click to upload' : 'Drop an image here or click to upload'
            }),
            el('p', {
                style: 'font-size: 12px; margin-top: 6px; color: var(--text-muted);',
                textContent: isVideo ? 'MP4, AVI, MOV up to 100MB' : 'JPG, PNG, WebP up to 16MB'
            }),
            input
        ]);

        area.replaceChildren(drop);
    }

    document.querySelectorAll('.demo-tab').forEach((tab) => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.demo-tab').forEach((t) => t.classList.remove('active'));
            tab.classList.add('active');
            renderDemoTab(tab.dataset.demo);
        });
    });

    document.querySelectorAll('.faq-question').forEach((btn) => {
        btn.addEventListener('click', () => {
            const item = btn.closest('.faq-item');
            const isOpen = item.classList.toggle('open');
            btn.setAttribute('aria-expanded', String(isOpen));
        });
    });

    // Animated KPI count-ups when visible
    function initStatCountUps() {
        const nums = document.querySelectorAll('.stat-number[data-count]');
        if (!nums.length) return;
        const trigger = (node) => {
            const target = parseFloat(node.dataset.count);
            const decimals = parseInt(node.dataset.decimals || '0', 10);
            const prefix = node.dataset.prefix || '';
            const suffix = node.dataset.suffix || '';
            motion?.animateCountUp(node, target, { decimals, prefix, suffix, duration: 900 });
        };
        if (typeof IntersectionObserver === 'undefined') {
            nums.forEach(trigger);
            return;
        }
        const io = new IntersectionObserver((entries) => {
            entries.forEach((e) => {
                if (e.isIntersecting) {
                    trigger(e.target);
                    io.unobserve(e.target);
                }
            });
        }, { threshold: 0.35 });
        nums.forEach((n) => io.observe(n));
    }

    renderDemoTab('image');
    motion?.initTabPillGlide('.demo-tabs', '.demo-tab');
    motion?.bindMagneticButtons(document);
    motion?.initScrollReveals(document);
    initStatCountUps();
    syncUserSession().then((u) => { currentUser = u; });
})();
