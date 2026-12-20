(function () {
    'use strict';

    const { el, showToast, renderUnifiedHeader, syncUserSession } = window.RealyticsUI;
    const motion = window.RealyticsMotion;
    let currentUser = null;

    renderUnifiedHeader({ showSubtitle: true });

    function routeToApp() {
        if (currentUser) {
            showToast('Opening analysis workspace...');
            setTimeout(() => { window.location.href = '/app'; }, 400);
        } else {
            showToast('Create a free account to run analysis.');
            setTimeout(() => { window.location.href = '/register'; }, 700);
        }
    }

    function renderDemoTab(type) {
        const area = document.getElementById('demoArea');
        if (type === 'text') {
            area.replaceChildren(
                el('textarea', { rows: '5', placeholder: 'Paste sample text to verify...' }),
                el('button', {
                    type: 'button',
                    className: 'btn btn-confirm',
                    style: 'margin-top: 12px; width: 100%;',
                    textContent: 'Proceed to Analyze Text',
                    onClick: routeToApp
                })
            );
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
            className: 'demo-upload',
            onClick: () => input.click(),
            onDragover: (e) => e.preventDefault(),
            onDrop: (e) => { e.preventDefault(); routeToApp(); }
        }, [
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

    document.querySelectorAll('.faq-question').forEach((q) => {
        q.addEventListener('click', () => {
            const ans = q.nextElementSibling;
            const open = ans.classList.toggle('active');
            q.lastElementChild.textContent = open ? '−' : '+';
        });
    });

    renderDemoTab('image');
    motion?.initTabPillGlide('.demo-tabs', '.demo-tab');
    motion?.bindMagneticButtons(document);
    syncUserSession().then((u) => { currentUser = u; });
})();