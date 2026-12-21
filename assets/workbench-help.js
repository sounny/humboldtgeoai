(function () {
    'use strict';

    const TOUR_KEY = 'humboldt_tour_done';
    const TOUR_STEPS = [
        {
            targetId: 'layers-panel',
            title: '1. Spatial Layer Stack & @layer Handles',
            body: 'Drop GeoJSON, KML, or CSV files here or click presets to create @layer handles you can toggle, zoom, export, and chain into analysis tools.'
        },
        {
            targetId: 'map-stage',
            title: '2. Interactive Map & Drawing Toolbar',
            body: 'Draw Points, Lines, and Polygons directly on the map, measure geodesic distances, inspect attributes, or run active-layer Quick Ops.'
        },
        {
            targetId: 'copilot-panel',
            title: '3. Copilot Modes & Local Bridge',
            body: 'Run 16 browser-native tools instantly with zero key, use BYO LLM (16 browser tools or top-12 hybrid routed tools when connected), or connect Local Python via geoai serve --port 8765.'
        },
        {
            targetId: 'rtab-runner',
            title: '4. All 161 Tools & Ctrl+K Palette',
            body: 'Browse all 14 toolboxes or press Ctrl+K anywhere to jump straight to any tool, inject your active @layer handle, and execute live or copy the CLI snippet.'
        },
        {
            targetId: 'help-btn',
            title: '5. Help Center & Illustrated Guide',
            body: 'Press ? anytime to open the 8-tab Help dialog, review keyboard shortcuts, troubleshoot bridge setup, or open the full illustrated Guide.'
        }
    ];

    let tourIndex = 0;

    function clearTourHighlight() {
        document.querySelectorAll('.tour-highlight').forEach(el => el.classList.remove('tour-highlight'));
    }

    function positionTourCard(targetEl) {
        const card = document.getElementById('welcome-tour-card');
        if (!card || !targetEl) return;
        const rect = targetEl.getBoundingClientRect();
        const cardW = 330;
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        let left = rect.right + 14;
        if (left + cardW > vw - 16) left = Math.max(16, rect.left - cardW - 14);
        if (rect.width > vw * 0.45) left = Math.max(16, Math.round((vw - cardW) / 2));
        let top = Math.max(64, Math.min(vh - 220, rect.top + 16));
        card.style.left = `${left}px`;
        card.style.top = `${top}px`;
    }

    function ensureTourTargetVisible(targetEl) {
        if (!targetEl || typeof window.togglePanel !== 'function') return false;
        const btnMap = {
            'layers-panel': 'toggle-left-btn',
            'copilot-panel': 'toggle-right-btn',
            'bottom-drawer': 'toggle-bottom-btn'
        };
        const panel = targetEl.closest('#layers-panel, #copilot-panel, #bottom-drawer') || targetEl;
        if (panel && panel.id && panel.classList.contains('collapsed') && btnMap[panel.id]) {
            window.togglePanel(panel.id, document.getElementById(btnMap[panel.id]));
            return true;
        }
        return false;
    }

    function renderTourStep() {
        const card = document.getElementById('welcome-tour-card');
        if (!card) return;
        clearTourHighlight();
        const step = TOUR_STEPS[tourIndex];
        const targetEl = document.getElementById(step.targetId);
        if (targetEl) {
            const expanded = ensureTourTargetVisible(targetEl);
            targetEl.classList.add('tour-highlight');
            positionTourCard(targetEl);
            if (expanded) {
                setTimeout(() => positionTourCard(targetEl), 220);
            }
        }
        document.getElementById('tour-step-counter').innerText = `Step ${tourIndex + 1} of ${TOUR_STEPS.length}`;
        document.getElementById('tour-step-title').innerText = step.title;
        document.getElementById('tour-step-body').innerText = step.body;
        const prevBtn = document.getElementById('tour-prev-btn');
        const nextBtn = document.getElementById('tour-next-btn');
        if (prevBtn) prevBtn.disabled = tourIndex === 0;
        if (nextBtn) nextBtn.innerText = tourIndex === TOUR_STEPS.length - 1 ? 'Finish' : 'Next';
        card.classList.add('visible');
    }

    function dismissWelcomeTour(markDone = true) {
        clearTourHighlight();
        const card = document.getElementById('welcome-tour-card');
        if (card) card.classList.remove('visible');
        if (markDone) {
            try { localStorage.setItem(TOUR_KEY, '1'); } catch (_e) {}
        }
    }

    function startWelcomeTour() {
        closeHelpDialog();
        tourIndex = 0;
        renderTourStep();
    }

    function nextTourStep() {
        if (tourIndex < TOUR_STEPS.length - 1) {
            tourIndex += 1;
            renderTourStep();
        } else {
            dismissWelcomeTour(true);
        }
    }

    function prevTourStep() {
        if (tourIndex > 0) {
            tourIndex -= 1;
            renderTourStep();
        }
    }

    function switchHelpTab(tabId, btn) {
        const dlg = document.getElementById('help-dialog');
        if (!dlg) return;
        dlg.querySelectorAll('.help-tab-btn').forEach(b => b.classList.remove('active'));
        dlg.querySelectorAll('.help-pane').forEach(p => p.classList.remove('active'));
        if (btn) btn.classList.add('active');
        const target = document.getElementById(tabId);
        if (target) target.classList.add('active');
    }

    function openHelpDialog(tabId) {
        const dlg = document.getElementById('help-dialog');
        if (!dlg) return;
        if (tabId) {
            const btn = dlg.querySelector(`.help-tab-btn[data-help-tab="${tabId}"]`);
            switchHelpTab(tabId, btn);
        }
        if (!dlg.open) dlg.showModal();
    }

    function closeHelpDialog() {
        const dlg = document.getElementById('help-dialog');
        if (dlg && dlg.open) dlg.close();
    }

    function isEditableTarget(el) {
        if (!el) return false;
        const tag = (el.tagName || '').toLowerCase();
        return tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
    }

    window.openHelpDialog = openHelpDialog;
    window.closeHelpDialog = closeHelpDialog;
    window.switchHelpTab = switchHelpTab;
    window.replayWelcomeTour = startWelcomeTour;
    window.dismissWelcomeTour = dismissWelcomeTour;
    window.nextTourStep = nextTourStep;
    window.prevTourStep = prevTourStep;

    document.addEventListener('keydown', e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            if (typeof window.openCommandPalette === 'function') {
                window.openCommandPalette();
            }
            return;
        }
        if (e.key === '?' && !e.ctrlKey && !e.metaKey && !e.altKey && !isEditableTarget(e.target)) {
            e.preventDefault();
            openHelpDialog();
            return;
        }
        if (e.key === 'Escape') {
            const helpDlg = document.getElementById('help-dialog');
            if (helpDlg && helpDlg.open) {
                helpDlg.close();
                return;
            }
            const shareDlg = document.getElementById('share-dialog');
            if (shareDlg && shareDlg.open) {
                shareDlg.close();
                return;
            }
            const palDlg = document.getElementById('command-palette-dialog');
            if (palDlg && palDlg.open) {
                palDlg.close();
                return;
            }
            const tourCard = document.getElementById('welcome-tour-card');
            if (tourCard && tourCard.classList.contains('visible')) {
                dismissWelcomeTour(true);
                return;
            }
            if (typeof state !== 'undefined' && state.drawMode !== 'pan' && typeof cancelActiveDrawing === 'function') {
                cancelActiveDrawing();
            }
        }
    });

    window.addEventListener('DOMContentLoaded', () => {
        let done = false;
        try { done = Boolean(localStorage.getItem(TOUR_KEY)); } catch (_e) {}
        const sp = new URLSearchParams(window.location.search || '');
        const hasLaunchParam = sp.has('preset') || sp.has('mission') || sp.has('case') || sp.has('data') || sp.has('q');
        if (!done && !hasLaunchParam && !window.matchMedia('(max-width: 640px)').matches) {
            setTimeout(() => renderTourStep(), 250);
        }
    });
})();
