(function () {
    'use strict';

    const API_BASE = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost'
    ? 'http://127.0.0.1:5000'
    : 'https://major-project-3b49.onrender.com';
    const { el, showToast, renderUnifiedHeader, syncUserSession } = window.RealyticsUI;
    const motion = window.RealyticsMotion;
    let currentUser = null;
    let remainingTrials = 1;

    renderUnifiedHeader({
        onToggleSidebar: () => {
            document.getElementById('sidebar')?.classList.toggle('open');
        }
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

    function displayResult(data) {
        const resultArea = document.getElementById('resultArea');
        const isAI = Boolean(data.isAI);
        const confidenceNum = Math.min(100, Math.max(0, Number(data.confidence) || 0));
        const confidenceText = confidenceNum.toFixed(1);
        const label = isAI ? 'AI-GENERATED' : 'HUMAN-CREATED';
        const summaryText = `REALYTICS Analysis: ${label} (${confidenceText}% confidence)`;

        const fill = el('div', { className: 'confidence-fill' });
        fill.style.width = `${confidenceText}%`;

        const card = el('div', { className: 'result-card' }, [
            el('div', {
                className: isAI ? 'badge ai' : 'badge human',
                style: 'font-size: 13px; padding: 6px 14px; margin-bottom: 12px;',
                textContent: label
            }),
            el('div', { className: 'confidence-bar' }, [fill]),
            el('p', { style: 'font-size: 14px; color: var(--text-primary);' }, [
                'Confidence Score: ',
                el('strong', { textContent: `${confidenceText}%` })
            ]),
            el('div', { className: 'action-buttons' }, [
                el('button', {
                    type: 'button',
                    className: 'btn btn-outline btn-sm',
                    textContent: 'Copy Result',
                    onClick: () => {
                        navigator.clipboard.writeText(summaryText);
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
                style: 'font-size: 12px; color: var(--text-muted); margin-top: 14px;',
                textContent: currentUser
                    ? 'Saved to your account history.'
                    : 'Sign in or register to retain analysis logs.'
            })
        ]);

        if (motion?.handoffContent) motion.handoffContent(resultArea, card);
        else resultArea.replaceChildren(card);
    }

    async function performAnalysis(formData) {
        const loadingDiv = document.getElementById('loading');
        const resultArea = document.getElementById('resultArea');
        const textBtn = document.getElementById('analyzeTextBtn');

        loadingDiv.style.display = 'none';
        if (motion?.renderSkeletonRows) motion.renderSkeletonRows(resultArea, 2, 64);
        else {
            loadingDiv.style.display = 'block';
            resultArea.replaceChildren();
        }
        motion?.setButtonProgress(textBtn, 0.35, 'Analyzing...');

        try {
            const token = localStorage.getItem('realytics_token');
            const headers = token ? { 'Authorization': `Bearer ${token}` } : {};
            const res = await fetch(`${API_BASE}/api/analyze`, {
                method: 'POST',
                headers: headers,
                body: formData
            });
            motion?.setButtonProgress(textBtn, 0.85, 'Finalizing...');
            const data = await res.json();
            loadingDiv.style.display = 'none';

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
                    el('div', { className: 'result-card' }, [
                        el('p', {
                            style: 'color: var(--cancel-bg); font-size: 13px;',
                            textContent: `Error: ${data.error || 'Analysis failed'}`
                        })
                    ])
                );
            }
        } catch (_) {
            loadingDiv.style.display = 'none';
            resultArea.replaceChildren(
                el('div', { className: 'result-card' }, [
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

            const items = history.slice(0, 6).map((item) =>
                el('div', {
                    className: 'history-item',
                    onClick: () => { window.location.href = '/dashboard'; }
                }, [
                    el('div', {
                        style: 'display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;'
                    }, [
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
                        style: 'font-size: 12px; color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;',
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
            document.getElementById(`${tab}Tab`).style.display = 'block';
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
        motion?.bindVelocityTilt('.workspace-shell', 2.5);
        loadRecentHistory();
    })();
})();