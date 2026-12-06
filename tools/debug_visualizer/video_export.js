/* Drive clips and montages. The server shares its renderer with the export CLI. */
(() => {
    let dialog, info = null, clips = [], currentJob = null, timer = null, selectionVersion = 0;
    const $ = id => document.getElementById(`phv-video-${id}`);
    const apiURL = path => `${(window.PHILVIZ_API_BASE || '/api').replace(/\/$/, '')}${path.replace(/^\/api/, '')}`;
    const recordingURL = name => name.split('/').map(encodeURIComponent).join('/');
    const seconds = n => `${Number(n).toFixed(1)}s`;
    const notify = (text, error = false) => {
        $('status').textContent = text;
        $('status').classList.toggle('video-error', error);
    };
    async function json(url, options) {
        const response = await fetch(apiURL(url), options);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
        return data;
    }
    function saveClips() {
        try { sessionStorage.setItem('philviz-video-clips', JSON.stringify(clips)); } catch (_) { /* optional */ }
    }
    function renderClips() {
        const list = $('clips');
        list.replaceChildren();
        clips.forEach((clip, index) => {
            const row = document.createElement('li');
            const text = document.createElement('span');
            text.textContent = `${index + 1}. ${clip.label || clip.recording.split('/').pop()} · ${seconds(clip.start)} – ${clip.end == null ? 'end' : seconds(clip.end)}`;
            row.appendChild(text);
            for (const [label, title, action, disabled] of [
                ['↑', 'Move clip up', () => { [clips[index - 1], clips[index]] = [clips[index], clips[index - 1]]; }, index === 0],
                ['↓', 'Move clip down', () => { [clips[index], clips[index + 1]] = [clips[index + 1], clips[index]]; }, index === clips.length - 1],
                ['Remove', 'Remove clip', () => clips.splice(index, 1), false]
            ]) {
                const button = document.createElement('button');
                button.type = 'button'; button.textContent = label; button.title = title;
                button.setAttribute('aria-label', `${title}: ${clip.label || clip.recording}`);
                button.disabled = disabled; button.onclick = () => { action(); saveClips(); renderClips(); };
                row.appendChild(button);
            }
            list.appendChild(row);
        });
        $('count').textContent = `${clips.length} clip${clips.length === 1 ? '' : 's'} · exported in this order`;
        $('empty').hidden = clips.length > 0;
        $('export').disabled = !clips.length || Boolean(currentJob && ['queued', 'exporting'].includes(currentJob.status));
    }
    async function loadInfo() {
        const version = ++selectionVersion;
        info = null;
        $('source').textContent = 'Reading drive…';
        $('add').disabled = $('whole').disabled = $('maneuvers').disabled = true;
        const name = $('recording').value;
        if (!name) { $('source').textContent = 'Choose a drive to add footage.'; return; }
        try {
            const result = await json(`/api/recording/${recordingURL(name)}/video-info`);
            if (version !== selectionVersion) return;
            info = result;
            $('start').value = '0';
            $('end').value = String(Math.floor(info.duration * 1000) / 1000);
            $('start').max = $('end').max = String(info.duration);
            $('label').value = info.track;
            const camera = info.cameras.front || info.cameras.topdown;
            const rate = camera.capture_fps;
            $('source').textContent = `${seconds(info.duration)} recorded${rate ? ` · about ${rate.toFixed(1)} saved camera frames/sec` : ' · one saved camera frame'}.`;
            $('quality').textContent = !rate || rate < 10
                ? 'This drive has sparse camera captures. Export holds each saved image until the next; full-rate recordings make smoother videos.' : '';
            $('add').disabled = $('whole').disabled = false;
            $('maneuvers').disabled = !info.maneuvers.length;
            $('maneuvers').title = info.maneuvers.length ? 'Add clips around detected lane changes' : 'No lane changes detected; choose a time range instead';
        } catch (error) {
            if (version === selectionVersion) { $('source').textContent = ''; notify(error.message, true); }
        }
    }
    function addClip(whole = false) {
        if (!info) return;
        const start = whole ? 0 : Number($('start').value);
        const end = whole ? null : Number($('end').value);
        if (!Number.isFinite(start) || start < 0 || (end != null && (!Number.isFinite(end) || end <= start || end > info.duration))) {
            notify('Choose a start before the end, within the drive duration.', true); return;
        }
        if (clips.length >= 30) { notify('A montage can contain up to 30 clips.', true); return; }
        clips.push({ recording: $('recording').value, start, end, label: $('label').value.trim() });
        saveClips(); renderClips(); notify('Clip added. Add another drive or export this video.');
    }
    async function poll() {
        clearTimeout(timer);
        if (!currentJob) return;
        try {
            currentJob = await json(`/api/video/exports/${currentJob.id}`);
            $('progress').value = currentJob.progress || 0;
            const active = ['queued', 'exporting'].includes(currentJob.status);
            $('cancel').hidden = !active; $('cancel').disabled = false;
            $('export').disabled = active || !clips.length;
            if (currentJob.status === 'done') {
                notify(`Video ready · ${seconds(currentJob.duration)}`);
                $('download').href = apiURL(currentJob.download_url);
                $('download').hidden = false;
                $('preview').src = `${apiURL(currentJob.download_url)}?inline=1`;
                $('preview').hidden = false;
            } else if (currentJob.status === 'error') {
                notify(currentJob.error || 'Export failed. Please try again.', true);
            } else if (currentJob.status === 'cancelled') {
                notify('Export cancelled. Your clip list is saved.');
            } else {
                notify(currentJob.status === 'queued' ? 'Queued for export…' : `Exporting… ${Math.round(currentJob.progress * 100)}%`);
                timer = setTimeout(poll, 750);
            }
        } catch (error) { notify(error.message, true); $('export').disabled = !clips.length; }
    }
    async function startExport() {
        if (!clips.length) return;
        $('export').disabled = true; $('download').hidden = $('preview').hidden = true;
        $('preview').pause(); $('preview').removeAttribute('src'); $('progress').value = 0;
        notify('Preparing video…');
        try {
            currentJob = await json('/api/video/exports', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ clips, view: $('view').value, labels: $('labels').checked,
                    fps: 30, playback_rate: Number($('speed').value) }) });
            try { sessionStorage.setItem('philviz-video-job', currentJob.id); } catch (_) { /* optional */ }
            await poll();
        } catch (error) { notify(error.message, true); $('export').disabled = false; }
    }
    function build() {
        dialog = document.createElement('dialog'); dialog.id = 'phv-video-dialog';
        dialog.setAttribute('aria-labelledby', 'phv-video-title');
        dialog.innerHTML = `
          <div class="video-heading"><h2 id="phv-video-title">Export drive video</h2><button type="button" id="phv-video-close" aria-label="Close video export">✕</button></div>
          <p>Export a full drive, trim a clip, or combine maneuvers from several recordings.</p>
          <label>Drive<select id="phv-video-recording"></select></label>
          <p id="phv-video-source"></p><p id="phv-video-quality" class="video-quality"></p>
          <div class="video-fields"><label>Start (seconds)<input id="phv-video-start" type="number" min="0" step="0.1" value="0"></label>
          <label>End (seconds)<input id="phv-video-end" type="number" min="0" step="0.1"></label>
          <label>Clip title<input id="phv-video-label" maxlength="120" placeholder="Passing a slow car"></label></div>
          <div class="video-actions"><button type="button" id="phv-video-add" disabled>Add time range</button><button type="button" id="phv-video-whole" disabled>Add entire drive</button>
          <button type="button" id="phv-video-maneuvers" disabled>Add lane-change clips</button></div>
          <h3>Your video</h3><p id="phv-video-count"></p><p id="phv-video-empty">No clips yet. Add a drive or a time range above.</p><ol id="phv-video-clips"></ol>
          <div class="video-fields"><label>Camera<select id="phv-video-view"><option value="front">Front camera</option><option value="topdown">Top-down camera</option><option value="split">Front + top-down</option></select></label>
          <label>Playback speed<select id="phv-video-speed"><option value="0.5">0.5× slow motion</option><option value="1" selected>1× real time</option><option value="2">2× speed</option></select></label>
          <label class="video-checkbox"><input id="phv-video-labels" type="checkbox" checked>Speed and maneuver labels</label></div>
          <div class="video-actions"><button type="button" id="phv-video-export" class="btn btn-primary" disabled>Export MP4</button><button type="button" id="phv-video-cancel" hidden>Cancel export</button>
          <a id="phv-video-download" class="btn btn-primary" hidden download>Download MP4</a></div>
          <progress id="phv-video-progress" value="0" max="1" aria-label="Video export progress"></progress>
          <p id="phv-video-status" role="status" aria-live="polite"></p><video id="phv-video-preview" controls preload="metadata" hidden></video>`;
        document.body.appendChild(dialog);
        $('close').onclick = () => dialog.close();
        $('recording').onchange = loadInfo;
        $('add').onclick = () => addClip(false); $('whole').onclick = () => addClip(true);
        $('maneuvers').onclick = () => {
            if (!info) return;
            if (clips.length + info.maneuvers.length > 30) { notify('The montage would exceed 30 clips. Remove a clip first.', true); return; }
            clips.push(...info.maneuvers.map(c => ({ recording: $('recording').value, ...c })));
            saveClips(); renderClips(); notify('Lane-change clips added. Review their order and titles before exporting.');
        };
        $('export').onclick = startExport;
        $('cancel').onclick = async () => {
            $('cancel').disabled = true;
            try { await json(`/api/video/exports/${currentJob.id}`, { method: 'DELETE' }); notify('Cancelling export…'); }
            catch (error) { notify(error.message, true); }
        };
        try {
            const saved = JSON.parse(sessionStorage.getItem('philviz-video-clips') || '[]');
            if (Array.isArray(saved)) clips = saved.filter(c => c && typeof c.recording === 'string').slice(0, 30);
            const id = sessionStorage.getItem('philviz-video-job');
            if (/^[0-9a-f]{32}$/.test(id || '')) currentJob = { id };
        } catch (_) { /* optional */ }
        renderClips();
    }
    window.PhilVizVideoExport = {
        open(recording) {
            if (!dialog) build();
            const source = document.getElementById('recording-select');
            $('recording').replaceChildren(...Array.from(source.options).map(o => o.cloneNode(true)));
            $('recording').value = recording || source.value;
            dialog.showModal(); loadInfo(); renderClips();
            if (currentJob) poll();
        }
    };
})();
