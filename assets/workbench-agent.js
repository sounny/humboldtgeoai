(function () {
    'use strict';

    const FALLBACK_BROWSER_TOOLS = [
        {
            type: 'function',
            function: {
                name: 'geocode_locations',
                description: 'Geocode place names into WGS84 GeoJSON points.',
                parameters: {
                    type: 'object',
                    properties: { locations: { type: 'string', description: 'Semicolon-separated place names.' } },
                    required: ['locations']
                }
            }
        },
        {
            type: 'function',
            function: {
                name: 'query_iss_position_and_passes',
                description: 'Fetch live International Space Station position and visibility footprint.',
                parameters: { type: 'object', properties: {} }
            }
        },
        {
            type: 'function',
            function: {
                name: 'query_earthquakes',
                description: 'Query live USGS earthquakes GeoJSON feed.',
                parameters: {
                    type: 'object',
                    properties: {
                        min_magnitude: { type: 'number', description: 'Minimum magnitude.' },
                        limit: { type: 'integer', description: 'Maximum events.' }
                    }
                }
            }
        }
    ];

    function getBrowserToolDefinitions() {
        const cat = window.HUMBOLDT_TOOLS_CATALOG;
        if (!cat || !Array.isArray(cat.tools)) {
            return FALLBACK_BROWSER_TOOLS.slice();
        }
        return cat.tools
            .filter(t => BROWSER_TOOLS.has(t.name))
            .map(t => ({
                type: 'function',
                function: {
                    name: t.name,
                    description: t.description,
                    parameters: t.input_schema || { type: 'object', properties: {} }
                }
            }));
    }

    function appendToolCard(opts) {
        const box = document.getElementById('agent-stream-log');
        if (!box) return;
        const toolName = opts.tool || 'tool';
        const isOk = opts.ok !== false;
        const ms = Number.isFinite(opts.ms) ? Math.round(opts.ms) : null;
        const tags = Array.isArray(opts.tags) ? opts.tags.filter(Boolean) : [];
        const argsStr = typeof opts.args === 'string'
            ? opts.args
            : JSON.stringify(opts.args || {}, null, 2);
        const resultStr = String(opts.resultPreview || '').trim();

        const details = document.createElement('details');
        details.className = 'tool-call-card';
        const statusCls = isOk ? 'b-success' : 'b-error';
        const statusTxt = isOk ? 'OK' : 'ERR';
        const msBadge = ms !== null ? `<span class="badge-pill">${ms} ms</span>` : '';
        const tagHtml = tags.map(t => `<span class="badge-pill">${escapeHtml(t)}</span>`).join('');

        details.innerHTML =
            `<summary>` +
                `<span class="log-badge ${statusCls}">${statusTxt}</span>` +
                `<span class="tool-card-name">${escapeHtml(toolName)}</span>` +
                `<span class="tool-card-meta">${tagHtml}${msBadge}</span>` +
            `</summary>` +
            `<div class="tool-card-body">` +
                `<div class="tool-card-label">Arguments</div>` +
                `<pre class="tool-card-pre">${escapeHtml(argsStr)}</pre>` +
                (resultStr
                    ? `<div class="tool-card-label">Result</div><pre class="tool-card-pre">${escapeHtml(resultStr)}</pre>`
                    : '') +
            `</div>`;
        box.appendChild(details);
        box.scrollTop = box.scrollHeight;
    }

    async function buildHybridLlmTools(promptText) {
        const browserDefs = getBrowserToolDefinitions();
        if (!state.bridgeConnected) {
            return { tools: browserDefs, routedCount: 0, hybrid: false };
        }
        try {
            await syncUnsyncedLayersToBridge();
            const resp = await bridgeFetch(`${state.bridgeUrl}/api/route`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ q: String(promptText || ''), top_k: 12 })
            });
            if (!resp.ok) {
                return { tools: browserDefs, routedCount: 0, hybrid: false };
            }
            const data = await resp.json();
            const merged = new Map();
            let routedCount = 0;
            (data.tools || []).forEach(t => {
                if (!t || !t.name) return;
                routedCount += 1;
                merged.set(t.name, {
                    type: 'function',
                    function: {
                        name: t.name,
                        description: t.description || '',
                        parameters: t.parameters || { type: 'object', properties: {} }
                    }
                });
            });
            browserDefs.forEach(def => {
                const name = def.function?.name;
                if (name && !merged.has(name)) {
                    merged.set(name, def);
                }
            });
            return { tools: Array.from(merged.values()), routedCount, hybrid: true };
        } catch (_err) {
            return { tools: browserDefs, routedCount: 0, hybrid: false };
        }
    }

    function resolveLlmProvider(key, model) {
        if (key.startsWith('AIza') || /^gemini-/.test(model)) {
            return {
                name: 'Google AI Studio',
                endpoint: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions'
            };
        }
        if (key.startsWith('sk-or-') || model.includes('/')) {
            return {
                name: 'OpenRouter',
                endpoint: 'https://openrouter.ai/api/v1/chat/completions'
            };
        }
        return {
            name: 'OpenAI',
            endpoint: 'https://api.openai.com/v1/chat/completions'
        };
    }

    async function executeHybridByoLlm(promptText) {
        const key = document.getElementById('llm-api-key').value.trim();
        const model = document.getElementById('llm-model').value;
        if (!key) {
            appendLog('ERROR', 'Enter an OpenAI, OpenRouter, or Google AI Studio API key above.');
            return;
        }
        const isGeminiModel = /^gemini-/.test(model);
        const isAiStudioKey = key.startsWith('AIza');
        if (isAiStudioKey && !isGeminiModel) {
            appendLog('ERROR', 'Google AI Studio keys need a Gemini model; pick one from the list.');
            return;
        }
        if (isGeminiModel && !isAiStudioKey) {
            appendLog('ERROR', 'Gemini models require a Google AI Studio API key (AIza...).');
            return;
        }
        const provider = resolveLlmProvider(key, model);
        const endpoint = provider.endpoint;

        const toolBundle = await buildHybridLlmTools(promptText);
        if (!toolBundle.hybrid) {
            appendLog(
                'THOUGHT',
                'Local Python bridge offline: using 16 browser tools. Start "geoai serve --port 8765" and connect the bridge to unlock all 138 tools.'
            );
        } else {
            appendLog(
                'THOUGHT',
                `Hybrid toolset active (${toolBundle.tools.length} tools: top-${toolBundle.routedCount} Python bridge + 16 browser tools).`
            );
        }

        const layerSummary = state.layers.length
            ? `\nActive @layers: ${state.layers.map(l => `${l.handle} (${l.featureCount} ${l.geomTypes.join('/')})`).join('; ')}`
            : '';
        const systemPrompt = toolBundle.hybrid
            ? `You are Humboldt Spatial Copilot with ${toolBundle.tools.length} hybrid GIS tools (browser + local Python bridge). Prefer @layer handles when referencing existing layers and report factual results.${layerSummary}`
            : `You are Humboldt Spatial Copilot with 16 browser GIS tools. Use them accurately and report concise factual outputs.${layerSummary}`;

        const messages = [
            { role: 'system', content: systemPrompt },
            ...state.chatHistory.slice(-8),
            { role: 'user', content: promptText }
        ];

        appendLog('THOUGHT', `Calling ${model} (${provider.name})...`);
        for (let step = 0; step < 5; step++) {
            const resp = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${key}` },
                body: JSON.stringify({ model, messages, tools: toolBundle.tools, tool_choice: 'auto' })
            });
            if (!resp.ok) {
                appendLog('ERROR', `LLM HTTP ${resp.status}`);
                return;
            }
            const data = await resp.json();
            const msg = data.choices?.[0]?.message;
            if (!msg) return;
            messages.push(msg);

            if (msg.tool_calls?.length) {
                for (const tc of msg.tool_calls) {
                    const fn = tc.function.name;
                    let args = {};
                    try { args = JSON.parse(tc.function.arguments || '{}'); } catch (_e) {}
                    const t0 = performance.now();
                    try {
                        let out;
                        let runtimeTag;
                        if (BROWSER_TOOLS.has(fn)) {
                            runtimeTag = 'Browser';
                            out = await runBrowserTool(fn, args);
                        } else if (state.bridgeConnected) {
                            runtimeTag = 'Python Bridge';
                            out = await invokeLocalBridgeTool(fn, args, null, { quiet: true });
                        } else {
                            runtimeTag = 'Offline';
                            out = { error: `Tool "${fn}" requires the local Python bridge (geoai serve --port 8765).` };
                        }
                        const ms = performance.now() - t0;
                        const ok = !(out && out.error);
                        const preview = typeof out === 'string'
                            ? out.slice(0, 320)
                            : JSON.stringify(out).slice(0, 320);
                        appendToolCard({ tool: fn, args, ok, ms, resultPreview: preview, tags: [runtimeTag] });
                        messages.push({
                            role: 'tool',
                            tool_call_id: tc.id,
                            name: fn,
                            content: JSON.stringify(out).slice(0, 4000)
                        });
                    } catch (toolErr) {
                        const ms = performance.now() - t0;
                        appendToolCard({
                            tool: fn,
                            args,
                            ok: false,
                            ms,
                            resultPreview: toolErr.message,
                            tags: ['Error']
                        });
                        messages.push({
                            role: 'tool',
                            tool_call_id: tc.id,
                            name: fn,
                            content: JSON.stringify({ error: toolErr.message })
                        });
                    }
                }
                continue;
            }
            if (msg.content) {
                state.chatHistory.push(
                    { role: 'user', content: promptText },
                    { role: 'assistant', content: msg.content }
                );
                if (state.chatHistory.length > 20) state.chatHistory = state.chatHistory.slice(-20);
                appendLog('SUCCESS', msg.content);
            }
            return;
        }
    }

    // Command Palette (Ctrl+K)
    let paletteActiveIdx = 0;
    let paletteFiltered = [];

    function renderPaletteList() {
        const listEl = document.getElementById('palette-results');
        const inputEl = document.getElementById('palette-search');
        const cat = window.HUMBOLDT_TOOLS_CATALOG;
        if (!listEl || !cat || !Array.isArray(cat.tools)) return;

        const q = (inputEl?.value || '').trim().toLowerCase();
        paletteFiltered = cat.tools.filter(t => {
            if (!q) return true;
            return t.name.toLowerCase().includes(q)
                || (t.description || '').toLowerCase().includes(q)
                || (t.category || '').toLowerCase().includes(q);
        }).slice(0, 40);

        if (paletteActiveIdx >= paletteFiltered.length) paletteActiveIdx = 0;

        if (!paletteFiltered.length) {
            listEl.innerHTML = '<div style="padding:14px; text-align:center; color:var(--text-muted); font-size:0.78rem;">No matching tools found.</div>';
            return;
        }

        listEl.innerHTML = paletteFiltered.map((t, idx) => {
            const badge = BROWSER_TOOLS.has(t.name) ? 'Browser' : (state.bridgeConnected ? 'Python' : 'CLI/Local');
            const activeCls = idx === paletteActiveIdx ? 'active' : '';
            return `
                <button type="button" class="palette-item ${activeCls}" onclick="pickPaletteTool('${escapeHtml(t.name)}')">
                    <div style="min-width:0; text-align:left;">
                        <div style="font-family:var(--font-mono); font-size:0.78rem; font-weight:700;">${escapeHtml(t.name)}</div>
                        <div style="font-size:0.71rem; color:var(--text-secondary); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(t.category || '')} - ${escapeHtml(t.description || '')}</div>
                    </div>
                    <span class="badge-pill">${badge}</span>
                </button>
            `;
        }).join('');
    }

    function openCommandPalette() {
        const dlg = document.getElementById('command-palette-dialog');
        if (!dlg) return;
        paletteActiveIdx = 0;
        const inputEl = document.getElementById('palette-search');
        if (inputEl) inputEl.value = '';
        renderPaletteList();
        if (!dlg.open) dlg.showModal();
        if (inputEl) setTimeout(() => inputEl.focus(), 20);
    }

    function closeCommandPalette() {
        const dlg = document.getElementById('command-palette-dialog');
        if (dlg && dlg.open) dlg.close();
    }

    function pickPaletteTool(toolName) {
        closeCommandPalette();
        const rightPanel = document.getElementById('copilot-panel');
        if (rightPanel && rightPanel.classList.contains('collapsed')) {
            togglePanel('copilot-panel', document.getElementById('toggle-right-btn'));
        }
        switchRightTab('pane-runner', document.getElementById('rtab-runner'));
        selectCatalogTool(toolName);
    }

    window.appendToolCard = appendToolCard;
    window.buildBrowserLlmTools = async function (promptText) {
        const bundle = await buildHybridLlmTools(promptText);
        return bundle.tools;
    };
    window.executeByoLlm = executeHybridByoLlm;
    window.openCommandPalette = openCommandPalette;
    window.closeCommandPalette = closeCommandPalette;
    window.filterPaletteTools = function () {
        paletteActiveIdx = 0;
        renderPaletteList();
    };
    window.pickPaletteTool = pickPaletteTool;

    window.addEventListener('DOMContentLoaded', () => {
        const paletteInput = document.getElementById('palette-search');
        if (paletteInput) {
            paletteInput.addEventListener('keydown', e => {
                if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    if (paletteFiltered.length) {
                        paletteActiveIdx = (paletteActiveIdx + 1) % paletteFiltered.length;
                        renderPaletteList();
                    }
                } else if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    if (paletteFiltered.length) {
                        paletteActiveIdx = (paletteActiveIdx - 1 + paletteFiltered.length) % paletteFiltered.length;
                        renderPaletteList();
                    }
                } else if (e.key === 'Enter' && paletteFiltered.length) {
                    e.preventDefault();
                    pickPaletteTool(paletteFiltered[paletteActiveIdx].name);
                }
            });
        }
    });
})();
