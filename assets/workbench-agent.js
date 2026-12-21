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
                'Local Python bridge offline: using 16 browser tools. Start "geoai serve --port 8765" and connect the bridge to unlock all 164 tools.'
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

    function appendMissionCard(opts) {
        const box = document.getElementById('agent-stream-log');
        if (!box) return;
        const plan = Array.isArray(opts.plan) ? opts.plan : [];
        const telemetry = opts.telemetry || {};
        const reportMd = String(opts.reportMarkdown || '').trim();
        const sessionId = opts.sessionId ? String(opts.sessionId) : '';
        const planHtml = plan.length
            ? `<ol style="margin:4px 0 6px 16px; padding:0; font-size:0.72rem;">${plan.map(p => `<li>${escapeHtml(String(p))}</li>`).join('')}</ol>`
            : '<div style="font-size:0.72rem; color:var(--text-muted);">Direct synthesis completed.</div>';
        const telSummary = [
            `steps=${telemetry.step_count ?? 0}`,
            `calls=${telemetry.tool_calls_count ?? 0}`,
            `${Math.round(Number(telemetry.total_ms || 0))} ms`,
            `cache=${telemetry.cache_hits ?? 0}`,
            `repairs=${telemetry.repairs_count ?? 0}`
        ].join(' | ');

        const details = document.createElement('details');
        details.className = 'tool-call-card';
        details.open = true;
        details.innerHTML =
            `<summary>` +
                `<span class="log-badge b-thought">MISSION</span>` +
                `<span class="tool-card-name">${escapeHtml(String(opts.goal || 'GeoAI Mission').slice(0, 48))}</span>` +
                `<span class="tool-card-meta"><span class="badge-pill">${escapeHtml(telSummary)}</span></span>` +
            `</summary>` +
            `<div class="tool-card-body">` +
                (sessionId ? `<div style="font-size:0.7rem; color:var(--text-muted); margin-bottom:4px;">Session: <code>${escapeHtml(sessionId)}</code></div>` : '') +
                `<div class="tool-card-label">Execution Plan</div>` +
                planHtml +
                (reportMd ? `<div class="tool-card-label">Mission Report (Markdown)</div><pre class="tool-card-pre">${escapeHtml(reportMd)}</pre>` : '') +
            `</div>`;
        box.appendChild(details);
        box.scrollTop = box.scrollHeight;
    }

    async function ensureLocalBridgeReady() {
        if (!state.bridgeConnected) {
            const ok = await pingLocalBridge(false);
            if (!ok) {
                appendLog('ERROR', 'Local bridge offline. Run "geoai serve" locally to enable the 164-tool Python agent harness.');
                return false;
            }
        }
        await syncUnsyncedLayersToBridge();
        return true;
    }

    function applyLocalLayersAndHistory(promptText, replyText, geojsons, sourceLabel) {
        Object.entries(geojsons || {}).forEach(([handle, fc]) => {
            addOrUpdateLayer(handle, fc, sourceLabel || 'local_agent', { syncedToBridge: true });
        });
        const cleanReply = replyText || 'Completed.';
        state.chatHistory.push({ role: 'user', content: promptText }, { role: 'assistant', content: cleanReply });
        if (state.chatHistory.length > 20) state.chatHistory = state.chatHistory.slice(-20);
        appendLog('SUCCESS', cleanReply);
    }

    async function executeLocalMission(goalText) {
        const ready = await ensureLocalBridgeReady();
        if (!ready) return;
        const promptText = String(goalText || '').trim();
        if (!promptText) {
            appendLog('ERROR', 'Enter a mission goal in the prompt box first.');
            return;
        }
        appendLog('TOOL', 'Running autonomous GeoAI Mission (POST /api/mission)...');
        try {
            const resp = await bridgeFetch(`${state.bridgeUrl}/api/mission`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    goal: promptText,
                    history: state.chatHistory.slice(-10),
                    top_k: 12,
                    max_steps: 12
                })
            });
            const data = await resp.json();
            if (!resp.ok || data.error) {
                appendLog('ERROR', data.error || `Local mission HTTP ${resp.status}`);
                return;
            }
            const t = data.telemetry || {};
            appendLog(
                'THOUGHT',
                `Mission (${data.provider}/${data.model}): ${t.step_count ?? 0} step(s), ${t.tool_calls_count ?? 0} call(s), ${Math.round(Number(t.total_ms || 0))} ms, cache_hits=${t.cache_hits ?? 0}.`
            );
            (data.trace || []).forEach(step => {
                const tags = ['Mission'];
                if (step.cached) tags.push('cached');
                if (step.repairs?.length) tags.push(`repaired: ${step.repairs.join('; ')}`);
                appendToolCard({
                    tool: step.tool,
                    args: step.args || {},
                    ok: step.ok,
                    ms: step.ms,
                    resultPreview: step.preview || (step.ok ? 'Completed' : (step.error || 'Failed')),
                    tags
                });
            });
            appendMissionCard({
                goal: promptText,
                plan: data.plan,
                telemetry: data.telemetry,
                reportMarkdown: data.report_markdown,
                sessionId: data.session_id
            });
            applyLocalLayersAndHistory(promptText, data.reply, data.geojsons, 'local_mission');
        } catch (err) {
            appendLog('ERROR', `Local mission failed: ${err.message}`);
        }
    }

    async function executeLocalHarnessChatLegacy(promptText) {
        appendLog('TOOL', 'Routing top-12 tools via Local Python HumboldtAgent (/api/chat)...');
        const resp = await bridgeFetch(`${state.bridgeUrl}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: promptText,
                history: state.chatHistory.slice(-10),
                top_k: 12
            })
        });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            appendLog('ERROR', data.error || `Local chat HTTP ${resp.status}`);
            return;
        }
        appendLog('THOUGHT', `Harness (${data.provider}/${data.model}): routed ${data.active_tools_count} tools (-${data.schema_tokens_saved_pct}% schema tokens).`);
        (data.trace || []).forEach(step => {
            const tags = ['Python Agent'];
            if (step.cached) tags.push('cached');
            if (step.repairs?.length) tags.push(`repaired: ${step.repairs.join('; ')}`);
            appendToolCard({
                tool: step.tool,
                args: step.args || {},
                ok: step.ok,
                ms: step.ms,
                resultPreview: step.preview || (step.ok ? 'Completed' : (step.error || 'Failed')),
                tags
            });
        });
        applyLocalLayersAndHistory(promptText, data.reply, data.geojsons, 'local_agent');
    }

    function handleSseFrame(promptText, evName, payload) {
        const kind = evName || payload?.event || payload?.type || 'message';
        if (kind === 'route') {
            appendLog('THOUGHT', `SSE Stream active: routed ${payload.active_tools_count} tools (-${payload.schema_tokens_saved_pct}% schema tokens).`);
            return false;
        }
        if (kind === 'tool_start') {
            appendLog('TOOL', `Step ${payload.step || 1}: invoking ${payload.tool}...`);
            return false;
        }
        if (kind === 'tool_end') {
            const entry = payload.entry || {};
            const tags = ['Python SSE'];
            if (payload.cached) tags.push('cached');
            if (payload.repairs?.length) tags.push(`repaired: ${payload.repairs.join('; ')}`);
            appendToolCard({
                tool: payload.tool,
                args: entry.args || {},
                ok: payload.ok,
                ms: payload.ms,
                resultPreview: payload.output_preview || (payload.ok ? 'Completed' : 'Failed'),
                tags
            });
            return false;
        }
        if (kind === 'error') {
            appendLog('ERROR', payload.error || 'Stream error.');
            return true;
        }
        if (kind === 'done') {
            applyLocalLayersAndHistory(promptText, payload.reply, payload.geojsons, 'local_agent');
            return true;
        }
        return false;
    }

    async function executeLocalHarnessChatStream(promptText) {
        const ready = await ensureLocalBridgeReady();
        if (!ready) return;

        const missionToggle = document.getElementById('mission-mode-toggle');
        if (missionToggle && missionToggle.checked) {
            await executeLocalMission(promptText);
            return;
        }

        appendLog('TOOL', 'Streaming Local Python HumboldtAgent (/api/chat/stream)...');
        try {
            const resp = await bridgeFetch(`${state.bridgeUrl}/api/chat/stream`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                body: JSON.stringify({
                    message: promptText,
                    history: state.chatHistory.slice(-10),
                    top_k: 12
                })
            });
            if (resp.status === 401) {
                appendLog('ERROR', 'Local bridge rejected or missed token. Paste the token from "geoai serve" and click Connect.');
                return;
            }
            const ctype = (resp.headers.get('content-type') || '').toLowerCase();
            if (!resp.ok || !resp.body || !ctype.includes('text/event-stream')) {
                await executeLocalHarnessChatLegacy(promptText);
                return;
            }

            const reader = resp.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';
            let completed = false;
            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const parts = buffer.split(/\r?\n\r?\n/);
                buffer = parts.pop() || '';
                for (const block of parts) {
                    if (!block.trim()) continue;
                    let evName = '';
                    const dataLines = [];
                    for (const line of block.split(/\r?\n/)) {
                        if (line.startsWith('event:')) evName = line.slice(6).trim();
                        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
                    }
                    if (!dataLines.length) continue;
                    try {
                        const parsed = JSON.parse(dataLines.join('\n'));
                        if (handleSseFrame(promptText, evName, parsed)) completed = true;
                    } catch (_parseErr) {}
                }
            }
            if (!completed && buffer.trim()) {
                const dataLines = buffer.split(/\r?\n/).filter(l => l.startsWith('data:')).map(l => l.slice(5).trim());
                if (dataLines.length) {
                    try {
                        handleSseFrame(promptText, '', JSON.parse(dataLines.join('\n')));
                    } catch (_e) {}
                }
            }
        } catch (_streamErr) {
            try {
                await executeLocalHarnessChatLegacy(promptText);
            } catch (legacyErr) {
                appendLog('ERROR', `Local harness chat failed: ${legacyErr.message}`);
            }
        }
    }

    async function triggerLocalMission() {
        if (state.mode !== 'local') setMode('local');
        const promptText = (document.getElementById('agent-prompt')?.value || '').trim();
        await executeLocalMission(promptText);
    }

    window.appendToolCard = appendToolCard;
    window.buildBrowserLlmTools = async function (promptText) {
        const bundle = await buildHybridLlmTools(promptText);
        return bundle.tools;
    };
    window.executeByoLlm = executeHybridByoLlm;
    window.executeLocalHarnessChat = executeLocalHarnessChatStream;
    window.executeLocalMission = executeLocalMission;
    window.triggerLocalMission = triggerLocalMission;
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
