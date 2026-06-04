"""Behavioral test for issue #353 — Local LLM endpoints behind an API key.

The admin "Local" add/test form previously sent only `base_url` (+ model_type),
so a self-hosted endpoint protected by an API key could never be added — it just
errored out. The backend `POST /api/model-endpoints` and `/model-endpoints/test`
already accept an `api_key` form field; the fix wires the new `adm-epLocalApiKey`
input into the local Test and Add handlers.

admin.js can't be imported standalone (browser-only deps), so — same approach as
tests/test_local_endpoint_js.py — we extract the two click-handler bodies from
source and run them under node with mocked DOM/FormData/fetch, asserting the
outgoing form data contains `api_key` exactly when the key field is filled.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_ADMIN_JS = _REPO / "static" / "js" / "admin.js"
_SETTINGS_JS = _REPO / "static" / "js" / "settings.js"
_GROUP_JS = _REPO / "static" / "js" / "group.js"
_MODEL_PICKER_JS = _REPO / "static" / "js" / "modelPicker.js"
_MODELS_JS = _REPO / "static" / "js" / "models.js"
_PRESETS_JS = _REPO / "static" / "js" / "presets.js"
_TASKS_JS = _REPO / "static" / "js" / "tasks.js"
_INDEX_HTML = _REPO / "static" / "index.html"
_HAS_NODE = shutil.which("node") is not None


def _extract_handler_body(src: str, marker: str) -> str:
    """Return the body (without the outer braces) of the arrow function that
    immediately follows `marker` in `src`, using a quote-aware brace matcher."""
    start = src.index(marker) + len(marker)
    brace = src.index("{", start)
    i = brace + 1
    depth = 1
    quote = None
    escaped = False
    while i < len(src):
        c = src[i]
        if quote:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == quote:
                quote = None
        elif c in "'\"`":
            quote = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[brace + 1:i]
        i += 1
    raise AssertionError(f"unbalanced braces after marker: {marker!r}")


_HARNESS = """
let appended = [];
class FormData {{ append(k, v) {{ appended.push([k, String(v)]); }} }}
const FIELDS = {fields};
function el(id) {{
  if (!(id in FIELDS)) return null;
  return {{
    get value() {{ return FIELDS[id]; }},
    set value(x) {{ FIELDS[id] = x; }},
    disabled: false, textContent: '',
    classList: {{ add() {{}}, remove() {{}} }},
  }};
}}
function _endpointMsg() {{ return {{ textContent: '', className: '' }}; }}
function _normalizeBaseUrl(u) {{ return u; }}
function _renderEndpointTestResult() {{}}
async function loadEndpoints() {{}}
async function _selectAddedModelInChat() {{}}
let _recentlyAddedEpId = null;
const localTestBtn = {{ disabled: false, textContent: '' }};
const localAddBtn = {{ disabled: false, textContent: '' }};
async function fetch() {{
  return {{ ok: true, async json() {{ return {{ id: 'x', models: [], online: true, status: 'ok' }}; }} }};
}}
async function run() {{ {body} }}
run().then(() => console.log(JSON.stringify(appended)))
     .catch((e) => {{ console.error(e); process.exit(2); }});
"""


def _run_handler(body: str, fields: dict) -> list:
    js = _HARNESS.format(fields=json.dumps(fields), body=body)
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=js, capture_output=True, text=True, cwd=str(_REPO), timeout=30,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}\n---\n{js}"
    return json.loads(proc.stdout.strip())


def _handler(marker: str) -> str:
    return _extract_handler_body(_ADMIN_JS.read_text(encoding="utf-8"), marker)


_TEST_MARKER = "localTestBtn.addEventListener('click', async () => "
_ADD_MARKER = "localAddBtn.addEventListener('click', async () => "


def test_local_form_has_api_key_input():
    html = _INDEX_HTML.read_text(encoding="utf-8")
    pos = html.find('id="adm-epLocalApiKey"')
    assert pos != -1, "adm-epLocalApiKey input missing from index.html"
    # Isolate the enclosing <input ...> tag and require it to be a masked field,
    # like the cloud form's API-key input.
    tag = html[html.rfind("<input", 0, pos):html.index(">", pos) + 1]
    assert 'type="password"' in tag, f"local API key must be a password input: {tag}"


def test_endpoint_toggle_refreshes_chatgpt_codex_status():
    src = _ADMIN_JS.read_text(encoding="utf-8")
    marker = "queryAll('[data-adm-toggle-ep]').forEach(btn => {"
    start = src.index(marker)
    end = src.index("queryAll('[data-adm-copy-url]')", start)
    block = src[start:end]

    assert "await _refreshAfterEndpointChange(epId)" in block
    assert "if (_refreshChatgptCodexStatus) _refreshChatgptCodexStatus();" in block


def test_chatgpt_codex_rows_hide_generic_endpoint_mutation_controls():
    src = _ADMIN_JS.read_text(encoding="utf-8")
    start = src.index("const rowHtml = data.map(ep => {")
    end = src.index("queryAll('[data-adm-toggle-ep]')", start)
    block = src[start:end]

    assert "${isCodexProvider ? '' : `<button class=\"admin-btn-sm\"" in block
    assert "${isCodexProvider ? '' : `<button class=\"admin-btn-delete\"" in block


def test_current_session_clone_paths_preserve_endpoint_id():
    group_src = _GROUP_JS.read_text(encoding="utf-8")
    model_picker_src = _MODEL_PICKER_JS.read_text(encoding="utf-8")
    models_src = _MODELS_JS.read_text(encoding="utf-8")
    presets_src = _PRESETS_JS.read_text(encoding="utf-8")
    tasks_src = _TASKS_JS.read_text(encoding="utf-8")

    assert "const key = `${mid}::${item.endpoint_id || item.url || ''}`;" in model_picker_src
    assert "const key = `${mid}::${item.endpoint_id || item.url || ''}`;" in group_src
    assert "function _modelKey(m)" in model_picker_src
    assert "function _modelKey(m)" in group_src
    assert "const byKey = new Map();" in model_picker_src
    assert "favs.some(x => _storedModelKey(x) === favKey)" in model_picker_src
    assert "function _normalizeStoredModels(list, byId)" in model_picker_src
    assert "const explicitMids = new Set(" in model_picker_src
    assert "if (explicitMids.has(value))" in model_picker_src
    assert "if (normalizedRecent.changed) _saveList(RECENT_KEY, normalizedRecent.list.slice(0, RECENT_MAX));" in model_picker_src
    assert "_pushRecent(_modelRef(m));" in model_picker_src
    assert "if (!modelId && !hadSessionModel && !_autoSelectingDefault" in model_picker_src
    assert "function _favoriteIndex(favs, modelRef)" in models_src
    assert "_toggleFavorite(mid, url, endpointId)" in models_src
    assert "function _normalizeFavoriteRefs(favs, groups)" in models_src
    assert "_favoriteIndex(favs, m) >= 0" in models_src
    assert "typeof value === 'string' && value === modelRef.mid" not in models_src
    assert "if (normalizedFavs.changed) _saveList(FAVORITES_KEY, normalizedFavs.list);" in model_picker_src
    assert "s.endpoint_id = m.endpointId || ''" in model_picker_src
    assert "s.endpoint_id = first.endpoint_id || ''" in model_picker_src
    assert "endpointId: s.endpoint_id || ''" in group_src
    assert "endpointId: p.endpointId || ''" in group_src
    assert "models.find(m => _modelKey(m) === modelSel.value)" in group_src
    assert "selected.add(key)" in group_src
    assert "selected.delete(key)" in group_src
    assert "selected.has(_modelKey(m))" in group_src
    assert "function _renderModeButton(modeBtn)" in group_src
    assert "_renderModeButton(modeBtn);" in group_src
    assert "assignments[key]" in group_src
    assert "models.filter(x => _modelKey(x) !== _modelKey(m))" in group_src
    assert "String(m.endpointId || '') === String(p.endpointId)" in group_src
    assert "|| models.find(m => m.mid === p.modelId)" not in group_src
    assert "selected.add(m.mid)" not in group_src
    assert "selected.has(m.mid)" not in group_src
    assert "assignments[m.mid]" not in group_src
    assert "if (models[0].endpointId) pfd.append('endpoint_id', models[0].endpointId);" in group_src
    assert "if (m.endpointId) fd.append('endpoint_id', m.endpointId);" in group_src
    assert "if (current.endpoint_id) fd.append('endpoint_id', current.endpoint_id);" in presets_src
    assert "const entryCodexEpId = codexMatch ? decodeURIComponent(codexMatch[1]) : '';" in tasks_src
    assert "if (!url && !entryCodexEpId)" in tasks_src
    assert "exactEndpoint?.endpoint_id || entryCodexEpId" in tasks_src


def test_ai_settings_filters_endpoints_not_visible_for_settings():
    src = _SETTINGS_JS.read_text(encoding="utf-8")
    start = src.index("async function _fetchModelEndpoints()")
    end = src.index("function _endpointLabel", start)
    block = src[start:end]

    assert "settings_visible !== false" in block


@pytest.mark.skipif(not _HAS_NODE, reason="node binary not on PATH")
@pytest.mark.parametrize("marker", [_TEST_MARKER, _ADD_MARKER])
def test_api_key_sent_when_filled(marker):
    fields = {"adm-epLocalUrl": "http://localhost:8002/v1",
              "adm-epLocalApiKey": "sk-secret", "adm-epLocalType": "llm"}
    appended = dict(_run_handler(_handler(marker), fields))
    assert appended.get("base_url") == "http://localhost:8002/v1"
    assert appended.get("api_key") == "sk-secret", f"api_key not sent: {appended}"


@pytest.mark.skipif(not _HAS_NODE, reason="node binary not on PATH")
@pytest.mark.parametrize("marker", [_TEST_MARKER, _ADD_MARKER])
def test_api_key_omitted_when_blank(marker):
    fields = {"adm-epLocalUrl": "http://localhost:8002/v1",
              "adm-epLocalApiKey": "", "adm-epLocalType": "llm"}
    keys = [k for k, _ in _run_handler(_handler(marker), fields)]
    assert "base_url" in keys
    assert "api_key" not in keys, "blank key must not be appended (avoids empty Bearer)"
