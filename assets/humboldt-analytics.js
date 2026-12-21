(function () {
    'use strict';

    var BLOCKED_KEYS = {
        key: 1, api_key: 1, apikey: 1, token: 1, secret: 1, password: 1,
        prompt: 1, message: 1, query: 1, text: 1, geojson: 1, coords: 1,
        coordinates: 1, lat: 1, lon: 1, latitude: 1, longitude: 1, email: 1,
        filename: 1, file_name: 1
    };

    function getDeviceClass() {
        var w = window.innerWidth || 1280;
        if (w <= 640) return 'mobile';
        if (w <= 1100) return 'tablet';
        return 'desktop';
    }

    function getPageKind() {
        var p = (window.location && window.location.pathname || '').toLowerCase();
        if (p.indexOf('workbench') !== -1) return 'workbench';
        if (p.indexOf('guide') !== -1) return 'guide';
        if (p.indexOf('reference') !== -1) return 'reference';
        return 'home';
    }

    function cleanLabel(raw) {
        return String(raw || '').replace(/[^\x20-\x7E]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 64);
    }

    function inferProvider(modelId) {
        var m = String(modelId || '');
        if (/^gemini-/.test(m)) return 'google_ai_studio';
        if (m.indexOf('/') !== -1) return 'openrouter';
        if (m) return 'openai';
        return 'unknown';
    }

    function sanitizeParams(raw) {
        var out = {
            device_class: getDeviceClass(),
            page_kind: getPageKind()
        };
        if (!raw || typeof raw !== 'object') return out;
        Object.keys(raw).forEach(function (k) {
            var lower = k.toLowerCase();
            if (BLOCKED_KEYS[lower] || lower.indexOf('key') !== -1 || lower.indexOf('token') !== -1) return;
            var v = raw[k];
            if (v === undefined || v === null) return;
            if (typeof v === 'boolean' || typeof v === 'number') {
                out[k] = v;
            } else {
                out[k] = String(v).slice(0, 64);
            }
        });
        return out;
    }

    function humboldtTrack(eventName, params) {
        try {
            if (navigator.doNotTrack === '1' || window.doNotTrack === '1') return;
            if (typeof window.gtag !== 'function') return;
            window.gtag('event', String(eventName || 'ui_action').slice(0, 40), sanitizeParams(params));
        } catch (_err) {
            // Telemetry never interrupts UI interaction.
        }
    }

    function parseTargetSlug(href) {
        var h = String(href || '');
        if (!h) return 'unknown';
        var m = h.match(/[?&](?:preset|case|mission)=([a-z0-9_-]+)/i);
        if (m && m[1]) return 'mission_' + m[1].toLowerCase();
        if (h.indexOf('workbench') !== -1) return 'workbench';
        if (h.indexOf('reference') !== -1) return 'reference';
        if (h.indexOf('guide') !== -1) return 'guide';
        if (h.indexOf('#playground') !== -1) return 'playground';
        if (h.indexOf('#cli') !== -1) return 'cli';
        return cleanLabel(h);
    }

    function wrapWorkbenchGlobals() {
        if (typeof window.runBrowserTool === 'function' && !window.runBrowserTool.__gaWrapped) {
            var origRunBrowser = window.runBrowserTool;
            var wrappedRunBrowser = async function (name, args) {
                try {
                    var res = await origRunBrowser.call(this, name, args);
                    humboldtTrack('wb_tool_run', {
                        tool_name: String(name || 'unknown'),
                        runtime: 'browser',
                        ok: !(res && res.error)
                    });
                    return res;
                } catch (err) {
                    humboldtTrack('wb_tool_error', { tool_name: String(name || 'unknown'), runtime: 'browser' });
                    throw err;
                }
            };
            wrappedRunBrowser.__gaWrapped = true;
            window.runBrowserTool = wrappedRunBrowser;
        }

        if (typeof window.executeSelectedCatalogTool === 'function' && !window.executeSelectedCatalogTool.__gaWrapped) {
            var origExecCatalog = window.executeSelectedCatalogTool;
            var wrappedExecCatalog = async function () {
                var sel = document.getElementById('runner-tool-select');
                var tname = sel && sel.value ? sel.value : 'unknown';
                humboldtTrack('wb_tool_run', { tool_name: tname, runtime: 'catalog', ok: true });
                return origExecCatalog.apply(this, arguments);
            };
            wrappedExecCatalog.__gaWrapped = true;
            window.executeSelectedCatalogTool = wrappedExecCatalog;
        }

        if (typeof window.importSingleFile === 'function' && !window.importSingleFile.__gaWrapped) {
            var origImport = window.importSingleFile;
            var wrappedImport = async function (file) {
                var name = file && file.name ? String(file.name) : '';
                var dot = name.lastIndexOf('.');
                var ext = dot !== -1 ? name.slice(dot + 1).toLowerCase() : 'unknown';
                humboldtTrack('wb_file_import', { file_ext: ext });
                return origImport.apply(this, arguments);
            };
            wrappedImport.__gaWrapped = true;
            window.importSingleFile = wrappedImport;
        }
    }

    function wireDelegatedListeners() {
        var pageKind = getPageKind();

        document.addEventListener('click', function (ev) {
            var target = ev.target && ev.target.closest ? ev.target.closest('a, button, input[type="checkbox"]') : null;
            if (!target) return;

            var href = target.getAttribute('href') || '';
            if (target.tagName === 'A') {
                if (href.indexOf('https://github.com/') === 0 || href.indexOf('https://aistudio.google.com/') === 0) {
                    var host = href.indexOf('aistudio.google.com') !== -1 ? 'google_ai_studio' : (href.indexOf('/releases') !== -1 ? 'github_release' : 'github_repo');
                    humboldtTrack('outbound_click', { destination: host });
                    return;
                }
                if (pageKind === 'home' && target.closest('.hero-cta, .hero-links, .hero-mission-strip')) {
                    humboldtTrack('cta_click', { cta_target: parseTargetSlug(href) });
                    return;
                }
                if ((pageKind === 'guide' || pageKind === 'reference') && (target.classList.contains('toc-link') || target.classList.contains('nav-item') || href.charAt(0) === '#')) {
                    humboldtTrack('doc_nav_click', { section: cleanLabel(href.replace(/^#/, '') || target.textContent) });
                    return;
                }
                if ((pageKind === 'guide' || pageKind === 'reference') && href.indexOf('workbench') !== -1) {
                    humboldtTrack('cta_click', { cta_target: 'workbench' });
                    return;
                }
            }

            if (pageKind === 'home') {
                if (target.classList.contains('preset-chip')) {
                    humboldtTrack('playground_preset', { preset_label: cleanLabel(target.textContent) });
                } else if (target.id === 'mode-client' || target.id === 'mode-llm') {
                    humboldtTrack('playground_mode', { mode: target.id === 'mode-llm' ? 'byo_llm' : 'browser_client' });
                } else if (target.classList.contains('copy-btn') || (target.getAttribute('onclick') || '').indexOf('copy') !== -1) {
                    humboldtTrack('cli_copy', { surface: 'home' });
                }
                return;
            }

            if (pageKind !== 'workbench') return;

            if (target.id === 'mode-browser' || target.id === 'mode-llm' || target.id === 'mode-local') {
                humboldtTrack('wb_mode_change', { mode: target.id.replace('mode-', '') });
            } else if (target.id === 'bridge-status-pill' || (target.getAttribute('onclick') || '').indexOf('pingLocalBridge') !== -1) {
                humboldtTrack('wb_bridge_probe', { trigger: target.id === 'bridge-status-pill' ? 'pill' : 'connect_btn' });
            } else if (target.classList.contains('preset-chip')) {
                humboldtTrack('wb_preset_click', { preset_label: cleanLabel(target.textContent) });
            } else if (target.closest('.quick-ops-grid')) {
                humboldtTrack('wb_quick_op', { op_name: cleanLabel(target.textContent) });
            } else if (target.closest('.map-toolbar')) {
                humboldtTrack('wb_draw_tool', { draw_action: cleanLabel(target.textContent) });
            } else if (target.id === 'theme-toggle') {
                humboldtTrack('wb_theme_toggle', { next_theme: document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark' });
            } else if (target.closest('#mobile-nav')) {
                humboldtTrack('wb_mobile_nav', { tab: target.id.replace('mnav-', '') });
            } else if (target.id === 'help-btn') {
                humboldtTrack('wb_help_open', { source: 'topbar' });
            } else if (target.id === 'share-btn') {
                humboldtTrack('wb_share_open', { source: 'topbar' });
            } else if (target.id === 'share-copy-btn' || target.id === 'share-native-btn' || target.id === 'share-linkedin-btn') {
                var shareAction = target.id === 'share-copy-btn' ? 'copy' : (target.id === 'share-native-btn' ? 'native' : 'linkedin');
                var shareSel = document.getElementById('share-preset-select');
                var shareSlug = shareSel && shareSel.value ? shareSel.value : 'view';
                humboldtTrack('wb_share_action', { action: shareAction, mission_slug: shareSlug });
            } else if (target.classList.contains('help-tab-btn')) {
                humboldtTrack('wb_help_tab', { tab_id: target.getAttribute('data-help-tab') || cleanLabel(target.textContent) });
            } else if (target.id === 'cmd-palette-btn') {
                humboldtTrack('wb_palette_open', { source: 'topbar' });
            } else if (target.id === 'local-mission-btn' || target.id === 'mission-mode-toggle') {
                humboldtTrack('wb_mission_trigger', { source: target.id === 'local-mission-btn' ? 'button' : 'toggle' });
            } else if ((target.getAttribute('onclick') || '').indexOf('exportActiveLayer') !== -1) {
                humboldtTrack('wb_layer_export', { format: cleanLabel(target.textContent).toLowerCase() });
            } else if ((target.getAttribute('onclick') || '').indexOf('copySelectedCli') !== -1 || (target.getAttribute('onclick') || '').indexOf('copyBridgeCommand') !== -1) {
                humboldtTrack('wb_cli_copy', { surface: 'workbench' });
            }
        }, true);

        document.addEventListener('change', function (ev) {
            var target = ev.target;
            if (!target) return;
            if (target.id === 'llm-model') {
                var modelId = String(target.value || '').slice(0, 64);
                var evName = pageKind === 'workbench' ? 'wb_model_select' : 'byo_model_select';
                humboldtTrack(evName, { provider: inferProvider(modelId), model: modelId });
            } else if (target.id === 'basemap-select') {
                humboldtTrack('wb_basemap_change', { basemap: String(target.value || 'unknown').slice(0, 32) });
            } else if (target.id === 'runner-category') {
                humboldtTrack('wb_runner_category', { category: String(target.value || 'all').slice(0, 48) });
            }
        }, true);

        if (pageKind === 'reference') {
            var searchTimer = null;
            var apiSearch = document.getElementById('api-search');
            if (apiSearch) {
                apiSearch.addEventListener('input', function () {
                    clearTimeout(searchTimer);
                    searchTimer = setTimeout(function () {
                        if (apiSearch.value && apiSearch.value.trim().length >= 3) {
                            humboldtTrack('ref_search_used', { len_bucket: apiSearch.value.trim().length > 10 ? 'long' : 'short' });
                        }
                    }, 900);
                });
            }
        }
    }

    window.humboldtTrack = humboldtTrack;

    function initAnalytics() {
        wireDelegatedListeners();
        wrapWorkbenchGlobals();
        setTimeout(wrapWorkbenchGlobals, 400);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initAnalytics);
    } else {
        initAnalytics();
    }
})();
