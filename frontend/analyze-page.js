(function () {
    'use strict';

    const API_BASE = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost'
        ? 'http://127.0.0.1:5000'
        : 'https://major-project-3b49.onrender.com';

    const { el, svgEl, showToast, renderUnifiedHeader, syncUserSession } = window.RealyticsUI;
    const motion = window.RealyticsMotion;
    let currentUser = null;
    let remainingTrials = 1;
    let scanTimer = null;

    const sidebar = document.getElementById('sidebar');
    const backdrop = document.getElementById('drawerBackdrop');

    function openHistoryDrawer() {
        sidebar?.classList.add('open');
        backdrop?.classList.add('show');
    }

    function closeHistoryDrawer() {
        sidebar?.classList.remove('open');
        backdrop?.classList.remove('show');
    }

    function toggleHistoryDrawer() {
        if (sidebar?.classList.contains('open')) closeHistoryDrawer();
        else openHistoryDrawer();
    }

    renderUnifiedHeader({ onToggleSidebar: toggleHistoryDrawer });

    document.getElementById('openHistoryBtn')?.addEventListener('click', openHistoryDrawer);
    document.getElementById('closeSidebarBtn')?.addEventListener('click', closeHistoryDrawer);
    backdrop?.addEventListener('click', closeHistoryDrawer);
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeHistoryDrawer();
    });

    function updateTrialUI() {
        const trialBanner = document.getElementById('trialBanner');
        const loginPrompt = document.getElementById('loginPrompt');
        const trialCount = document.getElementById('trialCount');

        if (currentUser) {
            trialBanner.style.display = 'none';
            loginPrompt.style.display = 'none';
        } else if (remainingTrials > 0) {
            trialBanner.style.display = 'flex';
            trialCount.textContent = String(remainingTrials);
            loginPrompt.style.display = 'none';
        } else {
            trialBanner.style.display = 'none';
            loginPrompt.style.display = 'block';
        }
    }

    function showFilePreview(file) {
        document.getElementById('filePreview')?.remove();
        const objectUrl = URL.createObjectURL(file);

        const mediaEl = file.type.startsWith('image/')
            ? el('img', { src: objectUrl, alt: 'Selected preview' })
            : el('video', { controls: 'controls', src: objectUrl });

        const sizeLabel = file.type.startsWith('image/')
            ? `${(file.size / 1024).toFixed(1)} KB`
            : `${(file.size / 1024 / 1024).toFixed(1)} MB`;

        const preview = el('div', { id: 'filePreview', className: 'file-preview' }, [
            mediaEl,
            el('div', { className: 'file-info', textContent: `${file.name} (${sizeLabel})` })
        ]);

        const activeUpload = document.querySelector('.tab-content:not([style*="display: none"]) .upload-area');
        if (activeUpload?.parentNode) {
            activeUpload.parentNode.insertBefore(preview, activeUpload.nextSibling);
        }
    }

    function resetAnalysis() {
        document.getElementById('resultArea').replaceChildren();
        document.getElementById('filePreview')?.remove();
        document.getElementById('imageInput').value = '';
        document.getElementById('videoInput').value = '';
        document.getElementById('textInput').value = '';
        showToast('Workspace cleared.');
    }

    function renderScanProgress(container) {
        const stepEls = ['Uploading sample', 'Extracting forensic signals', 'Scoring confidence'].map((txt, idx) =>
            el('span', { className: idx === 0 ? 'ry-scan-step is-active' : 'ry-scan-step', textContent: txt })
        );
        const box = el('div', { className: 'ry-scan-box ry-handoff-enter' }, [
            el('div', { className: 'ry-scan-line', 'aria-hidden': 'true' }),
            el('p', { style: 'font-size: 14px; font-weight: 600; color: var(--text-primary);', textContent: 'Running authentication scan...' }),
            el('div', { className: 'ry-scan-steps' }, stepEls)
        ]);
        container.replaceChildren(box);

        let step = 0;
        clearInterval(scanTimer);
        scanTimer = setInterval(() => {
            step = Math.min(stepEls.length - 1, step + 1);
            stepEls.forEach((s, i) => {
                s.classList.toggle('is-done', i < step);
                s.classList.toggle('is-active', i === step);
            });
        }, 700);
    }

    function displayResult(data) {
        const resultArea = document.getElementById('resultArea');
        const isAI = Boolean(data.isAI);
        const confidenceNum = Math.min(100, Math.max(0, Number(data.confidence) || 0));
        const confidenceText = confidenceNum.toFixed(1);
        const label = isAI ? 'AI-GENERATED' : 'HUMAN-CREATED';
        const summaryText = `REALYTICS Analysis: ${label} (${confidenceText}% confidence)`;

        const radius = 40;
        const circumference = 2 * Math.PI * radius;
        const ringFill = svgEl('circle', {
            class: `ry-score-ring-fill ${isAI ? 'is-ai' : 'is-human'}`,
            cx: '48', cy: '48', r: String(radius),
            'stroke-dasharray': circumference.toFixed(2),
            'stroke-dashoffset': circumference.toFixed(2)
        });
        const ring = svgEl('svg', { class: 'ry-score-ring', viewBox: '0 0 96 96', 'aria-hidden': 'true' }, [
            svgEl('circle', { class: 'ry-score-ring-track', cx: '48', cy: '48', r: String(radius) }),
            ringFill
        ]);

        const fill = el('div', { className: `confidence-fill ${isAI ? 'is-ai' : 'is-human'}` });
        const scoreValueEl = el('span', { className: 'score-ring-value', textContent: '0.0%' });

        const card = el('div', { className: 'result-card' }, [
            el('div', {
                className: isAI ? 'badge ai' : 'badge human',
                style: 'font-size: 12px; padding: 6px 16px;',
                textContent: label
            }),
            el('div', { className: 'score-ring-wrap' }, [ring, scoreValueEl]),
            el('div', { className: 'confidence-bar' }, [fill]),
            el('p', { style: 'font-size: 13px; color: var(--text-muted);' }, [
                'Confidence Score: ',
                el('strong', { style: 'color: var(--text-primary);', textContent: `${confidenceText}%` })
            ]),
            el('div', { className: 'action-buttons' }, [
                el('button', {
                    type: 'button',
                    className: 'btn btn-outline btn-sm',
                    textContent: 'Copy Result',
                    onClick: () => {
                        navigator.clipboard?.writeText(summaryText).catch(() => {});
                        showToast('Result copied to clipboard.', 'success');
                    }
                }),
                el('button', {
                    type: 'button',
                    className: 'btn btn-cancel btn-sm',
                    textContent: 'Clear / Reset',
                    onClick: resetAnalysis
                })
            ]),
            el('p', {
                style: 'font-size: 12px; color: var(--text-muted); margin-top: 6px;',
                textContent: currentUser
                    ? 'Saved to your account history.'
                    : 'Sign in or register to retain analysis logs.'
            })
        ]);

        if (motion?.handoffContent) motion.handoffContent(resultArea, card);
        else resultArea.replaceChildren(card);

        requestAnimationFrame(() => {
            const offset = circumference * (1 - confidenceNum / 100);
            ringFill.setAttribute('stroke-dashoffset', offset.toFixed(2));
            fill.style.width = `${confidenceText}%`;
            motion?.animateCountUp(scoreValueEl, confidenceNum, { decimals: 1, suffix: '%', duration: 760 });
        });
    }

    async function performAnalysis(formData) {
        const resultArea = document.getElementById('resultArea');
        const textBtn = document.getElementById('analyzeTextBtn');

        renderScanProgress(resultArea);
        motion?.setButtonProgress(textBtn, 0.38, 'Analyzing...');

        try {
            const token = localStorage.getItem('realytics_token');
            const headers = token ? { 'Authorization': `Bearer ${token}` } : {};
            const res = await fetch(`${API_BASE}/api/analyze`, {
                method: 'POST',
                headers,
                body: formData
            });
            motion?.setButtonProgress(textBtn, 0.88, 'Finalizing...');
            const data = await res.json();
            clearInterval(scanTimer);

            if (data.limit_reached) {
                remainingTrials = 0;
                updateTrialUI();
                resultArea.replaceChildren();
                showToast(data.error || 'Trial limit reached.', 'error');
                return;
            }

            if (data.success) {
                displayResult(data);
                if (!currentUser) {
                    remainingTrials = Number(data.remaining_trials) || 0;
                    updateTrialUI();
                }
                loadRecentHistory();
            } else {
                resultArea.replaceChildren(
                    el('div', { className: 'result-card ry-handoff-enter' }, [
                        el('p', {
                            style: 'color: var(--cancel-bg); font-size: 13px;',
                            textContent: `Error: ${data.error || 'Analysis failed'}`
                        })
                    ])
                );
            }
        } catch (_) {
            clearInterval(scanTimer);
            resultArea.replaceChildren(
                el('div', { className: 'result-card ry-handoff-enter' }, [
                    el('p', {
                        style: 'color: var(--cancel-bg); font-size: 13px;',
                        textContent: 'Network error. Please try again.'
                    })
                ])
            );
        } finally {
            motion?.clearButtonProgress(textBtn, 'Proceed & Analyze Text');
        }
    }

    async function loadRecentHistory() {
        const container = document.getElementById('recentHistory');
        const loginMsg = document.getElementById('loginToSeeHistory');

        if (!currentUser) {
            container.style.display = 'none';
            loginMsg.style.display = 'block';
            return;
        }

        container.style.display = 'flex';
        loginMsg.style.display = 'none';

        try {
            const token = localStorage.getItem('realytics_token');
            const res = await fetch(`${API_BASE}/api/history`, {
                headers: token ? { 'Authorization': `Bearer ${token}` } : {}
            });
            const history = await res.json();
            if (!Array.isArray(history) || history.length === 0) {
                container.replaceChildren(
                    el('p', { style: 'color: var(--text-muted); font-size: 13px;', textContent: 'No analyses recorded yet.' })
                );
                return;
            }

            const items = history.slice(0, 8).map((item) =>
                el('div', {
                    className: 'history-item',
                    onClick: () => { window.location.href = '/dashboard'; }
                }, [
                    el('div', { style: 'display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;' }, [
                        el('span', {
                            className: item.is_ai ? 'badge ai' : 'badge human',
                            textContent: item.is_ai ? 'AI' : 'Human'
                        }),
                        el('span', {
                            style: 'font-size: 11px; color: var(--text-muted);',
                            textContent: new Date(item.created_at).toLocaleDateString()
                        })
                    ]),
                    el('div', {
                        style: 'font-size: 12.5px; color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;',
                        textContent: String(item.filename || item.media_type || 'Untitled')
                    })
                ])
            );
            if (motion?.handoffContent) motion.handoffContent(container, items);
            else container.replaceChildren(...items);
        } catch (_) {
            container.replaceChildren();
        }
    }

    document.querySelectorAll('.tab-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
            btn.classList.add('active');
            const tab = btn.dataset.tab;
            document.querySelectorAll('.tab-content').forEach((c) => { c.style.display = 'none'; });
            const panel = document.getElementById(`${tab}Tab`);
            panel.style.display = 'flex';
            motion?.animatePanel(panel);
            document.getElementById('filePreview')?.remove();
        });
    });

    function bindDropzone(zoneId, inputId, mimePrefix, mediaType) {
        const zone = document.getElementById(zoneId);
        const input = document.getElementById(inputId);
        zone.addEventListener('click', () => input.click());
        zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
        zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            zone.classList.remove('dragover');
            const file = e.dataTransfer?.files?.[0];
            if (file && file.type.startsWith(mimePrefix)) {
                showFilePreview(file);
                const fd = new FormData();
                fd.append('file', file);
                fd.append('type', mediaType);
                performAnalysis(fd);
            } else {
                showToast(`Invalid file type for ${mediaType}.`, 'error');
            }
        });
        input.addEventListener('change', (e) => {
            const file = e.target?.files?.[0];
            if (file && file.type.startsWith(mimePrefix)) {
                showFilePreview(file);
                const fd = new FormData();
                fd.append('file', file);
                fd.append('type', mediaType);
                performAnalysis(fd);
            }
        });
    }

    bindDropzone('imageUpload', 'imageInput', 'image/', 'image');
    bindDropzone('videoUpload', 'videoInput', 'video/', 'video');

    document.getElementById('analyzeTextBtn').addEventListener('click', () => {
        const text = document.getElementById('textInput').value.trim();
        if (!text) return;
        const fd = new FormData();
        fd.append('text', text);
        fd.append('type', 'text');
        performAnalysis(fd);
    });

    document.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'Enter') {
            const text = document.getElementById('textInput').value.trim();
            if (text && document.getElementById('textTab').style.display !== 'none') {
                e.preventDefault();
                const fd = new FormData();
                fd.append('text', text);
                fd.append('type', 'text');
                performAnalysis(fd);
            }
        }
    });

    (async function init() {
        currentUser = await syncUserSession({ requireAuth: false });
        if (!currentUser) {
            try {
                const res = await fetch(`${API_BASE}/api/check_trial`, { credentials: 'same-origin' });
                const data = await res.json();
                remainingTrials = Number(data.free_remaining) || 0;
            } catch (_) {}
        }
        updateTrialUI();
        motion?.initTabPillGlide('.tabs', '.tab-btn');
        motion?.bindMagneticButtons(document);
        motion?.initScrollReveals(document);
        loadRecentHistory();
    })();
})();
