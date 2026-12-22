(function () {
    'use strict';

    const API_BASE = window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost'
        ? 'http://127.0.0.1:5000'
        : 'https://major-project-3b49.onrender.com';

    const { el, svgEl, showToast, renderUnifiedHeader, syncUserSession } = window.RealyticsUI;
    const motion = window.RealyticsMotion;

    let allHistory = [];
    let pendingDeleteIds = [];
    let inspectedRecordId = null;
    let selectedRows = new Set();
    let currentPage = 1;
    const itemsPerPage = 10;

    renderUnifiedHeader();

    const inspectorDrawer = document.getElementById('inspectorDrawer');
    const inspectorBackdrop = document.getElementById('inspectorBackdrop');
    const inspectorBody = document.getElementById('inspectorBody');

    function closeInspector() {
        inspectorDrawer?.classList.remove('open');
        inspectorBackdrop?.classList.remove('show');
        inspectedRecordId = null;
    }

    async function openInspector(item) {
        inspectedRecordId = String(item.id);
        const isAI = Boolean(item.is_ai);
        const conf = Math.min(100, Math.max(0, Number(item.confidence) || 0));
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
        const scoreVal = el('span', { className: 'score-ring-value', textContent: '0.0%' });

        const explanationMount = el('div', { id: 'inspectorExplanation' }, [
            el('div', { className: 'ry-skeleton', style: 'height: 82px;' })
        ]);

        inspectorBody.replaceChildren(
            el('div', { className: 'inspector-ring-center' }, [
                el('div', { className: 'badge ' + (isAI ? 'ai' : 'human'), textContent: isAI ? 'AI-GENERATED' : 'HUMAN-CREATED' }),
                el('div', { className: 'score-ring-wrap' }, [ring, scoreVal])
            ]),
            el('div', { className: 'inspector-meta' }, [
                el('div', { className: 'meta-tile' }, [
                    el('div', { className: 'meta-tile-label', textContent: 'Media Type' }),
                    el('div', { className: 'meta-tile-val', textContent: String(item.media_type || '—').toUpperCase() })
                ]),
                el('div', { className: 'meta-tile' }, [
                    el('div', { className: 'meta-tile-label', textContent: 'Date' }),
                    el('div', { className: 'meta-tile-val', textContent: new Date(item.created_at).toLocaleDateString() })
                ]),
                el('div', { className: 'meta-tile', style: 'grid-column: span 2;' }, [
                    el('div', { className: 'meta-tile-label', textContent: 'Filename' }),
                    el('div', { className: 'meta-tile-val', textContent: String(item.filename || 'Untitled') })
                ]),
                el('div', { className: 'meta-tile', style: 'grid-column: span 2;' }, [
                    el('div', { className: 'meta-tile-label', textContent: 'Record ID' }),
                    el('div', { className: 'meta-tile-val', style: 'font-family: var(--font-mono); font-size: 12px;', textContent: String(item.id) })
                ])
            ]),
            el('div', {}, [
                el('div', { className: 'meta-tile-label', style: 'margin-bottom: 8px;', textContent: 'Forensic Explanation' }),
                explanationMount
            ])
        );

        inspectorDrawer.classList.add('open');
        inspectorBackdrop.classList.add('show');

        requestAnimationFrame(() => {
            const offset = circumference * (1 - conf / 100);
            ringFill.setAttribute('stroke-dashoffset', offset.toFixed(2));
            motion?.animateCountUp(scoreVal, conf, { decimals: 1, suffix: '%', duration: 720 });
        });

        try {
            const token = localStorage.getItem('realytics_token');
            const res = await fetch(`${API_BASE}/api/explain/${encodeURIComponent(item.id)}`, {
                headers: token ? { 'Authorization': `Bearer ${token}` } : {}
            });
            const data = await res.json();
            if (data.success && data.explanation) {
                explanationMount.replaceChildren(
                    el('div', { className: 'explanation-box ry-handoff-enter', textContent: String(data.explanation) })
                );
            } else {
                explanationMount.replaceChildren(
                    el('div', { className: 'explanation-box', style: 'color: var(--text-muted);', textContent: 'No detailed explanation available.' })
                );
            }
        } catch (_) {
            explanationMount.replaceChildren(
                el('div', { className: 'explanation-box', style: 'color: var(--cancel-bg);', textContent: 'Error loading forensic explanation.' })
            );
        }
    }

    document.getElementById('closeInspectorBtn')?.addEventListener('click', closeInspector);
    document.getElementById('inspectorDoneBtn')?.addEventListener('click', closeInspector);
    inspectorBackdrop?.addEventListener('click', closeInspector);
    document.getElementById('inspectorDeleteBtn')?.addEventListener('click', () => {
        if (!inspectedRecordId) return;
        const id = inspectedRecordId;
        closeInspector();
        openDeleteModal([id], 'Are you sure you want to delete this analysis record? This action cannot be undone.');
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            closeInspector();
            closeDeleteModal();
        }
    });

    function renderStats(history) {
        const total = history.length;
        const aiCount = history.filter((h) => h.is_ai).length;
        const avgConfidence = total
            ? (history.reduce((sum, h) => sum + (Number(h.confidence) || 0), 0) / total)
            : 0;
        const majority = total === 0 ? '—' : aiCount > total / 2 ? 'AI Generated' : 'Human Created';

        const defs = [
            { raw: total, decimals: 0, suffix: '', label: 'Total Analyses' },
            { raw: aiCount, decimals: 0, suffix: '', label: 'AI Detected' },
            { raw: avgConfidence, decimals: 1, suffix: '%', label: 'Avg Confidence' },
            { text: majority, label: 'Majority Classification' }
        ];

        const cards = defs.map((d) => {
            const valEl = el('div', { className: 'stat-value', textContent: d.text ?? '0' });
            const card = el('div', { className: 'stat-card' }, [
                valEl,
                el('div', { className: 'stat-label', textContent: d.label })
            ]);
            if (d.text === undefined) {
                requestAnimationFrame(() => motion?.animateCountUp(valEl, d.raw, { decimals: d.decimals, suffix: d.suffix, duration: 750 }));
            }
            return card;
        });

        document.getElementById('statsCards').replaceChildren(...cards);
    }

    async function loadHistory() {
        try {
            const token = localStorage.getItem('realytics_token');
            const res = await fetch(`${API_BASE}/api/history`, {
                headers: token ? { 'Authorization': `Bearer ${token}` } : {}
            });
            if (res.status === 401) { window.location.href = '/login'; return; }
            const data = await res.json();
            allHistory = Array.isArray(data) ? data : [];
            currentPage = 1;
            selectedRows.clear();
            applyFilters();
            renderStats(allHistory);
        } catch (_) {
            showToast('Failed to load audit records.', 'error');
        }
    }

    function applyFilters() {
        const typeFilter = document.getElementById('typeFilter').value;
        const resultFilter = document.getElementById('resultFilter').value;
        const searchTerm = document.getElementById('searchInput').value.toLowerCase();
        const startDate = document.getElementById('startDate').value;
        const endDate = document.getElementById('endDate').value;

        let filtered = [...allHistory];
        if (typeFilter) filtered = filtered.filter((h) => h.media_type === typeFilter);
        if (resultFilter) filtered = filtered.filter((h) => (resultFilter === 'ai' ? h.is_ai : !h.is_ai));
        if (searchTerm) filtered = filtered.filter((h) => String(h.filename || '').toLowerCase().includes(searchTerm));
        if (startDate) filtered = filtered.filter((h) => new Date(h.created_at) >= new Date(startDate));
        if (endDate) filtered = filtered.filter((h) => new Date(h.created_at) <= new Date(endDate));

        renderTable(filtered);
    }

    function renderTable(history) {
        const tbody = document.getElementById('historyTableBody');
        const startIndex = (currentPage - 1) * itemsPerPage;
        const pageItems = history.slice(startIndex, startIndex + itemsPerPage);

        if (pageItems.length === 0) {
            tbody.replaceChildren(
                el('tr', {}, [
                    el('td', {
                        colspan: '7',
                        style: 'text-align: center; padding: 40px; color: var(--text-muted);',
                        textContent: 'No matching analyses found.'
                    })
                ])
            );
            renderPagination(history.length);
            updateBulkActions();
            return;
        }

        const rows = pageItems.map((item) => {
            const idStr = String(item.id);
            const filenameStr = String(item.filename || 'Untitled');
            const confidenceStr = `${(Number(item.confidence) || 0).toFixed(1)}%`;

            const checkbox = el('input', {
                type: 'checkbox',
                className: 'row-checkbox',
                dataset: { id: idStr },
                onChange: () => {
                    if (selectedRows.has(idStr)) selectedRows.delete(idStr);
                    else selectedRows.add(idStr);
                    updateBulkActions();
                }
            });
            checkbox.checked = selectedRows.has(idStr);

            return el('tr', { className: 'ry-handoff-enter' }, [
                el('td', {}, [checkbox]),
                el('td', { className: 'tabular-nums', textContent: new Date(item.created_at).toLocaleDateString() }),
                el('td', { style: 'font-size: 11.5px; font-weight: 600; color: var(--text-muted);', textContent: String(item.media_type || '').toUpperCase() }),
                el('td', {
                    className: 'selectable-output',
                    style: 'max-width: 260px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-primary);',
                    title: filenameStr,
                    textContent: filenameStr
                }),
                el('td', {}, [
                    el('span', {
                        className: item.is_ai ? 'badge ai' : 'badge human',
                        textContent: item.is_ai ? 'AI' : 'Human'
                    })
                ]),
                el('td', { className: 'tabular-nums', textContent: confidenceStr }),
                el('td', { style: 'display: flex; gap: 8px;' }, [
                    el('button', {
                        type: 'button',
                        className: 'btn btn-outline btn-sm',
                        textContent: 'Inspect',
                        onClick: () => openInspector(item)
                    }),
                    el('button', {
                        type: 'button',
                        className: 'btn btn-cancel btn-sm',
                        textContent: 'Delete',
                        onClick: () => openDeleteModal([idStr], 'Are you sure you want to delete this analysis record?')
                    })
                ])
            ]);
        });

        tbody.replaceChildren(...rows);
        motion?.bindToggleSquash(tbody);
        renderPagination(history.length);
        updateBulkActions();
    }

    function renderPagination(total) {
        const mount = document.getElementById('paginationMount');
        const totalPages = Math.ceil(total / itemsPerPage);
        if (totalPages <= 1) { mount.replaceChildren(); return; }

        const prevBtn = el('button', {
            type: 'button',
            className: 'btn btn-outline btn-sm',
            textContent: 'Previous',
            onClick: () => { if (currentPage > 1) { currentPage--; applyFilters(); } }
        });
        prevBtn.disabled = currentPage === 1;

        const nextBtn = el('button', {
            type: 'button',
            className: 'btn btn-outline btn-sm',
            textContent: 'Next',
            onClick: () => { if (currentPage < totalPages) { currentPage++; applyFilters(); } }
        });
        nextBtn.disabled = currentPage === totalPages;

        mount.replaceChildren(
            el('div', { className: 'pagination' }, [
                el('span', { textContent: `Showing ${(currentPage - 1) * itemsPerPage + 1}–${Math.min(currentPage * itemsPerPage, total)} of ${total}` }),
                el('div', { className: 'pagination-controls' }, [
                    prevBtn,
                    el('span', { style: 'padding: 0 8px; color: var(--text-primary); font-weight: 600;', textContent: `${currentPage} / ${totalPages}` }),
                    nextBtn
                ])
            ])
        );
    }

    function updateBulkActions() {
        const count = selectedRows.size;
        document.getElementById('selectedCount').textContent = `${count} selected`;
        document.getElementById('bulkActionsBar')?.classList.toggle('has-selection', count > 0);
        document.getElementById('bulkDeleteBtn').style.display = count > 0 ? 'inline-flex' : 'none';
        document.getElementById('bulkExportBtn').style.display = count > 0 ? 'inline-flex' : 'none';
    }

    function openDeleteModal(ids, message) {
        pendingDeleteIds = ids;
        document.getElementById('deleteModalMessage').textContent = message;
        document.getElementById('deleteModal').classList.add('show');
    }

    function closeDeleteModal() {
        pendingDeleteIds = [];
        document.getElementById('deleteModal').classList.remove('show');
    }

    async function executeDelete() {
        if (pendingDeleteIds.length === 0) return;
        let deleted = 0;
        for (const id of pendingDeleteIds) {
            try {
                const token = localStorage.getItem('realytics_token');
                const res = await fetch(`${API_BASE}/api/delete/${encodeURIComponent(id)}`, {
                    method: 'DELETE',
                    headers: token ? { 'Authorization': `Bearer ${token}` } : {}
                });
                if (res.ok) { deleted++; selectedRows.delete(id); }
            } catch (_) {}
        }
        closeDeleteModal();
        showToast(`Deleted ${deleted} record(s).`, 'success');
        loadHistory();
    }

    function exportCsv() {
        if (selectedRows.size === 0) return;
        const selectedItems = allHistory.filter((h) => selectedRows.has(String(h.id)));
        const escapeCsv = (val) => `"${String(val ?? '').replace(/"/g, '""')}"`;

        let csv = 'Date,Type,Filename,Result,Confidence\n';
        selectedItems.forEach((item) => {
            csv += [
                escapeCsv(new Date(item.created_at).toLocaleDateString()),
                escapeCsv(item.media_type),
                escapeCsv(item.filename),
                escapeCsv(item.is_ai ? 'AI' : 'Human'),
                escapeCsv(item.confidence)
            ].join(',') + '\n';
        });

        const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = el('a', { href: url, download: `REALYTICS_audit_${Date.now()}.csv` });
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast(`Exported ${selectedItems.length} record(s).`, 'success');
    }

    document.getElementById('selectAllRows').addEventListener('change', (e) => {
        document.querySelectorAll('.row-checkbox').forEach((cb) => {
            cb.checked = e.target.checked;
            if (e.target.checked) selectedRows.add(cb.dataset.id);
            else selectedRows.delete(cb.dataset.id);
        });
        updateBulkActions();
    });

    document.getElementById('bulkDeleteBtn').addEventListener('click', () => {
        openDeleteModal([...selectedRows], `Delete ${selectedRows.size} selected analysis records? This action cannot be undone.`);
    });

    document.getElementById('bulkExportBtn').addEventListener('click', exportCsv);
    document.getElementById('cancelDeleteBtn').addEventListener('click', closeDeleteModal);

    const confirmDeleteBtn = document.getElementById('confirmDeleteBtn');
    if (motion?.bindHoldToDelete) {
        motion.bindHoldToDelete(confirmDeleteBtn, {
            durationMs: 850,
            labelIdle: 'Hold to Delete',
            onComplete: executeDelete
        });
    } else {
        confirmDeleteBtn.addEventListener('click', executeDelete);
    }

    ['typeFilter', 'resultFilter', 'startDate', 'endDate'].forEach((id) => {
        document.getElementById(id).addEventListener('change', () => { currentPage = 1; applyFilters(); });
    });
    document.getElementById('searchInput').addEventListener('input', () => { currentPage = 1; applyFilters(); });
    document.getElementById('resetFilters').addEventListener('click', () => {
        ['typeFilter', 'resultFilter', 'searchInput', 'startDate', 'endDate'].forEach((id) => {
            document.getElementById(id).value = '';
        });
        currentPage = 1;
        applyFilters();
    });

    (async function init() {
        const user = await syncUserSession({ requireAuth: true });
        if (user) {
            motion?.bindSearchExpand('.filters-bar', 'searchInput');
            motion?.bindToggleSquash(document);
            motion?.bindMagneticButtons(document);
            motion?.initScrollReveals(document);
            loadHistory();
        }
    })();
})();
