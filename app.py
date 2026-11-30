"""LoreSmith: a worldbuilding chatbot for storywriters, built with Streamlit.

Run with:  streamlit run app.py
Uses the free Gemini API (chat + embeddings), a local Chroma vector database for
document retrieval (RAG), and Python tools the model can call.
"""
import html
import json
import os
import re
import uuid
from pathlib import Path

import streamlit as st

import llm
import rag

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
APP_TITLE = "LoreSmith"
DB_PATH = os.getenv("LORESMITH_DB_PATH", "./loresmith_db")
MAX_INPUT_CHARS = 4000
MAX_HISTORY_MESSAGES = 10
MAX_LORE_CHARS_IN_PROMPT = 12000

CATEGORIES = [
    "Geography", "History", "Cultures", "Magic or Technology", "Factions",
    "Characters", "Creatures", "Religion", "Economy", "Languages", "Misc",
]
GENRES = [
    "Low fantasy", "High fantasy", "Dark fantasy", "Science fiction", "Cyberpunk",
    "Post-apocalyptic", "Steampunk", "Historical fiction", "Mythic / folklore",
    "Horror", "Other",
]
TONES = [
    "Gritty, grounded", "Epic and heroic", "Dark and tragic", "Mysterious",
    "Political intrigue", "Lighthearted", "Whimsical",
]
BADGE_COLORS = ["blue", "green", "orange", "red", "violet", "yellow", "gray"]
AUTO_CATEGORY = "Auto (detect from the idea)"

# Used only when the model leaves out its Category line. Event words win ties, so a
# place named in an event stays History, and a place on its own stays Geography.
CATEGORY_KEYWORDS = {
    "History": [
        "war", "battle", "plague", "collapse", "fall of", "founding", "founded", "revolution",
        "rebellion", "treaty", "era", "age of", "dynasty", "succession", "massacre", "famine",
        "conquest", "invasion", "uprising", "coup", "siege", "disaster", "betrayal", "exodus",
        "cataclysm", "schism", "reign",
    ],
    "Characters": [
        "character", "person", "people", "man", "woman", "king", "queen", "prince", "princess",
        "heir", "ruler", "hero", "villain", "wizard", "witch", "mage", "knight", "warrior",
        "soldier", "thief", "priest", "orphan", "lord", "lady", "captain", "bard", "assassin",
        "creature", "beast", "monster", "animal", "wolf", "dragon", "spirit", "ghost", "demon",
        "giant", "horse", "serpent", "mentor", "rival", "companion", "outcast", "tutor",
    ],
    "Geography": [
        "mountain", "mountains", "river", "valley", "forest", "island", "coast", "sea", "ocean",
        "desert", "swamp", "lake", "city", "town", "village", "capital", "harbor", "port",
        "region", "province", "territory", "land", "cliff", "cave", "canyon", "plain", "plains",
        "tundra", "climate", "landscape", "peninsula", "bay", "marsh", "highlands", "fortress",
        "isle", "ridge", "wasteland",
    ],
}
CATEGORY_TIE_ORDER = ["History", "Characters", "Geography"]


def normalize_category(label):
    """Match a model-written label to a category. Creatures are filed as Characters."""
    wanted = re.sub(r"[*_`]", "", label or "").strip().rstrip(".").lower()
    if wanted == "creatures":
        return "Characters"
    return next((c for c in CATEGORIES if c.lower() == wanted), None)


def guess_category(title, body):
    """Keyword fallback. Returns a category, or None when nothing clearly fits."""
    def score(words, text):
        return sum(len(re.findall(rf"\b{re.escape(w)}\b", text.lower())) for w in words)

    scores = {c: 3 * score(w, title) + score(w, body) for c, w in CATEGORY_KEYWORDS.items()}
    scores["History"] *= 2  # an event outweighs the place it happened in
    best = max(scores.values())
    if best < 2:
        return None
    return next(c for c in CATEGORY_TIE_ORDER if scores[c] == best)


def option_category(option, body, fallback):
    """Pick the category for a saved idea: the model's label, then keywords, then the sidebar choice."""
    label = normalize_category(option.get("category"))
    if label:
        return label
    guess = guess_category(option["title"], body)
    if guess:
        return guess
    return fallback if fallback in CATEGORIES else "Misc"


MODES = ["Suggest ideas", "Ask me questions", "Ask my documents", "Find gaps", "Check conflicts"]

MODE_DIRECTIVES = {
    "Suggest ideas": "Offer 3 to 5 distinct options using the option layout.",
    "Ask me questions": (
        "Do not offer ready-made options. Reply with 3 to 4 short guiding questions "
        "that help the writer develop the topic themselves."
    ),
    "Ask my documents": (
        "Answer the writer's question using only the reference material, the lore bible, "
        "and what the search tools return. Cite document names in square brackets. "
        "If they do not contain the answer, say so plainly. Do not offer options."
    ),
    "Find gaps": (
        "Review the lore bible and requirements. List under-developed or missing "
        "categories and topics, with one suggested next topic each. Do not invent lore."
    ),
    "Check conflicts": (
        "Compare saved entries against each other and against the requirements. "
        "List each contradiction with the entries involved, or say no conflicts were found."
    ),
}
GAPS_PROMPT = (
    "Review my lore bible and requirements. Tell me which categories are "
    "under-developed or missing, and suggest one next topic for each."
)
CONFLICT_PROMPT = (
    "Check my saved lore for contradictions, with each other or with my "
    "requirements. List each conflict and the entries involved, or say none were found."
)


# --------------------------------------------------------------------------
# State helpers
# --------------------------------------------------------------------------
def init_state():
    ss = st.session_state
    defaults = {
        "project_name": "Untitled World", "requirements": {}, "lore": [], "messages": [],
        "pending_prompt": None, "editing": None, "api_key": "", "saved_keys": set(),
        "notice": None, "mode": MODES[0], "save_category": AUTO_CATEGORY,
        "model": llm.DEFAULT_MODEL, "temperature": 1.0, "use_docs": True, "use_tools": True,
        "top_k": 4, "theme": "System", "quick_topic": "", "chunk_size": 800, "chunk_overlap": 100, "uploader_nonce": 0,
        "kb_id": uuid.uuid4().hex,  # each browser session gets its own document index
    }
    for key, value in defaults.items():
        ss.setdefault(key, value)


def notify(kind, message):
    st.session_state.notice = (kind, message)


def show_notice():
    notice = st.session_state.notice
    if not notice:
        return
    kind, message = notice
    st.session_state.notice = None
    if kind == "error":
        st.error(message)
    elif kind == "warning":
        st.warning(message)
    else:
        st.toast(message)


def idx(options, value):
    return options.index(value) if value in options else 0


def project_dict():
    ss = st.session_state
    return {
        "project_name": ss.project_name,
        "requirements": ss.requirements,
        "lore": ss.lore,
        "messages": ss.messages,
    }


def load_project():
    """on_change callback for the project file uploader."""
    ss = st.session_state
    f = ss.get("uploader")
    if f is None:
        return
    try:
        data = json.loads(f.getvalue().decode("utf-8"))
        lore = data.get("lore", [])
        requirements = data.get("requirements", {})
        messages = data.get("messages", [])
        if not isinstance(lore, list) or not isinstance(requirements, dict) or not isinstance(messages, list):
            raise ValueError("unexpected structure")
        ss.project_name = str(data.get("project_name", "Untitled World"))[:100]
        ss.requirements = requirements
        ss.lore = lore
        ss.messages = messages
        ss.saved_keys = set()
        ss.editing = None
        notify("info", "Project loaded.")
    except Exception:
        notify("error", "That file is not a valid LoreSmith project.")


def get_api_key():
    # Only the visitor's own key: a server-side key would be spent by every visitor.
    return st.session_state.get("api_key", "").strip() or None


@st.cache_resource
def chroma_client(path):
    return rag.make_client(path)


def get_kb():
    """This session's knowledge base. It can list and delete documents without an API key."""
    key = get_api_key()
    embedder = rag.GeminiEmbedder(key) if key else None
    # shortcut: old sessions' collections stay on disk; add cleanup if the DB folder grows too large.
    name = f"{rag.KnowledgeBase.default_name()}_{st.session_state.kb_id}"
    return rag.KnowledgeBase(chroma_client(DB_PATH), embedder, name)


# --------------------------------------------------------------------------
# Lore bible helpers
# --------------------------------------------------------------------------
def add_entry(category, title, text, connected=None):
    st.session_state.lore.append({
        "id": uuid.uuid4().hex[:10],
        "category": category if category in CATEGORIES else "Misc",
        "title": title.strip() or "Untitled",
        "text": text.strip(),
        "connected": connected or [],
    })


def delete_entry(entry_id):
    st.session_state.lore = [e for e in st.session_state.lore if e["id"] != entry_id]


def lore_for_prompt():
    lore = st.session_state.lore
    if not lore:
        return "(no saved entries yet)"
    lines = []
    for e in lore:
        line = f"[{e['category']}] {e['title']}: {e['text']}"
        if e.get("connected"):
            line += f" (Connected to: {', '.join(e['connected'])})"
        lines.append(line)
    return "\n".join(lines)[:MAX_LORE_CHARS_IN_PROMPT]


def genres_of(req):
    """Genres as a list. Older projects stored a single string."""
    g = req.get("genre", [])
    if isinstance(g, str):
        g = [g] if g else []
    return [x for x in g if x]


def requirements_block():
    r = st.session_state.requirements
    return "\n".join([
        f"Genre: {', '.join(genres_of(r))}",
        f"Tone: {r.get('tone', '')}",
        f"Setting: {r.get('setting', '') or 'not specified'}",
        f"World rules: {r.get('rules', '') or 'none given'}",
        f"Do NOT include: {r.get('avoid', '') or 'nothing specified'}",
    ])


# --------------------------------------------------------------------------
# Turn handling (RAG + tools + model call)
# --------------------------------------------------------------------------
def describe_error(exc):
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return "Gemini's free-tier rate limit was reached. Wait a minute and try again."
    if code in (400, 401, 403):
        return "Gemini rejected the request. Check your API key and the selected model."
    return f"The model call failed ({type(exc).__name__})."


def handle_turn(prompt):
    """Add the user's message, call the model, add the reply. Returns True on success."""
    ss = st.session_state
    prompt = prompt.strip()
    if not prompt:
        return False
    if not ss.requirements:
        notify("warning", "Save your requirements in the sidebar before generating ideas.")
        return False
    if len(prompt) > MAX_INPUT_CHARS:
        notify("error", f"Please keep messages under {MAX_INPUT_CHARS} characters.")
        return False

    ss.messages.append({"id": uuid.uuid4().hex[:8], "role": "user", "content": prompt})

    if llm.looks_like_injection(prompt):
        ss.messages.append({"id": uuid.uuid4().hex[:8], "role": "assistant", "content": llm.REFUSAL_INJECTION})
        return True

    api_key = get_api_key()
    if not api_key:
        ss.messages.pop()
        notify("error", "No Gemini API key found. Add one under Settings in the sidebar.")
        return False

    # RAG: retrieve passages from the writer's documents and attach them to this turn.
    kb = get_kb()
    use_docs = ss.use_docs and kb.count() > 0
    chunks = []
    if use_docs:
        try:
            chunks = kb.search(prompt, ss.top_k)
        except Exception as exc:
            notify("warning", f"Could not search your documents. Answering without them. ({describe_error(exc)})")

    history = [{"role": m["role"], "content": llm.sanitize(m["content"]) if m["role"] == "user" else m["content"]}
               for m in ss.messages[-MAX_HISTORY_MESSAGES:]]
    while history and history[0]["role"] != "user":
        history.pop(0)
    history[-1] = {"role": "user", "content": llm.with_reference(llm.sanitize(prompt), chunks)}

    # Agentic tools: the model decides when to call them.
    tools = None
    if ss.use_tools:
        doc_search = (lambda q: kb.search(q, ss.top_k)) if use_docs else None
        tools = llm.make_tools(list(ss.lore), doc_search)

    system = llm.build_system_prompt(
        requirements_block(), lore_for_prompt(), MODE_DIRECTIVES.get(ss.mode, MODE_DIRECTIVES[MODES[0]]))
    try:
        reply, calls = llm.generate_reply(api_key, ss.model, ss.temperature, system, history, tools)
    except Exception as exc:
        ss.messages.pop()
        notify("error", describe_error(exc))
        return False

    ss.messages.append({
        "id": uuid.uuid4().hex[:8], "role": "assistant", "content": reply,
        "sources": [{"source": c["source"], "chunk": c["chunk"], "score": c["score"], "text": c["text"][:300]}
                    for c in chunks],
        "tools": calls,
        "model": ss.model,
    })
    return True


# --------------------------------------------------------------------------
# Parsing model output
# --------------------------------------------------------------------------
OPT_HEADER = re.compile(r"^\s*\*\*Option\s*(\d+)\s*[:.\-]\s*(.+?)\*\*\s*$")
OPT_CATEGORY = re.compile(r"^\s*\*{1,2}Category:\*{1,2}\s*(.+?)\s*$", re.I)


def parse_options(text):
    pre, post, options, cur = [], [], [], None
    for line in text.splitlines():
        m = OPT_HEADER.match(line)
        if m:
            cur = {"num": m.group(1), "title": m.group(2).strip(), "body": [], "category": None}
            options.append(cur)
            continue
        if cur is not None:
            cm = OPT_CATEGORY.match(line)
            if cm:
                cur["category"] = cm.group(1)
            elif line.strip():
                cur["body"].append(line.strip())
            elif cur["body"]:
                cur = None
            continue
        (post if options else pre).append(line)
    return "\n".join(pre).strip(), options, "\n".join(post).strip()


def parse_entry(text):
    cat = re.search(r"\*\*Category:\*\*\s*(.+)", text)
    title = re.search(r"\*\*Title:\*\*\s*(.+)", text)
    if not (cat and title):
        return None
    wanted = cat.group(1).strip().lower()
    category = next((c for c in CATEGORIES if c.lower() == wanted), "Misc")
    body = [
        ln for ln in text.splitlines()
        if not ln.strip().startswith(("**Category:**", "**Title:**"))
    ]
    return {"category": category, "title": title.group(1).strip(), "text": "\n".join(body).strip()}


# --------------------------------------------------------------------------
# UI: sidebar
# --------------------------------------------------------------------------
THEMES = ["System", "Light", "Dark"]


def apply_theme(choice):
    """Pick the theme through Streamlit's own main-menu theme picker, so every widget is restyled.

    shortcut: Streamlit has no Python API to set the theme per viewer, so this clicks the built-in
    menu item (data-testid stMainMenuItem-theme-*); revisit if a Streamlit upgrade renames it.
    """
    st.html(f"""<script>
    (async () => {{
      const menu = document.querySelector('[data-testid="stMainMenu"] button');
      if (!menu) return;
      menu.click();
      for (let i = 0; i < 20; i++) {{
        const item = document.querySelector('[data-testid="stMainMenuItem-theme-{choice}"]');
        if (item) {{ item.click(); break; }}
        await new Promise(r => setTimeout(r, 50));
      }}
      document.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Escape', bubbles: true}}));
    }})();
    </script>""", unsafe_allow_javascript=True)


SPARKLE = '<div class="lore-sparkle"></div>'  # drawn in style.css; st.html strips inline SVG

# Tags <html> with the active theme so style.css can switch its own colors; Streamlit exposes no
# CSS hook for this. It re-checks whenever Streamlit restyles the app root.
THEME_TAG_JS = """<script>
(() => {
  if (window.__loreThemeTag) return;
  window.__loreThemeTag = true;
  const app = document.querySelector('.stApp');
  const tag = () => {
    const [r, g, b] = getComputedStyle(app).backgroundColor.match(/\\d+/g).map(Number);
    document.documentElement.dataset.loreTheme = (r * 299 + g * 587 + b * 114) / 1000 < 128 ? 'dark' : 'light';
  };
  tag();
  new MutationObserver(tag).observe(app, {attributes: true, attributeFilter: ['class']});
})();
</script>"""


def apply_style():
    st.html(Path(__file__).with_name("style.css"))
    st.html(THEME_TAG_JS, unsafe_allow_javascript=True)


def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.html(f'<div class="lore-brand">{SPARKLE}{APP_TITLE}</div>')
        st.subheader("Project")
        st.text_input("Project name", key="project_name")
        st.divider()

        st.subheader("Requirements")
        req = ss.requirements
        with st.form("req_form"):
            genre = st.multiselect("Genres", GENRES, default=[g for g in genres_of(req) if g in GENRES],
                                   placeholder="Choose one or more")
            tone = st.selectbox("Tone", TONES, index=idx(TONES, req.get("tone")))
            setting = st.text_input("Setting", value=req.get("setting", ""),
                                    placeholder="e.g. a river kingdom in the late iron age")
            rules = st.text_area("World rules", value=req.get("rules", ""), height=80,
                                 placeholder="e.g. Magic always has a cost")
            avoid = st.text_area("Do NOT include", value=req.get("avoid", ""), height=80,
                                 placeholder="e.g. Gods, dragons")
            if st.form_submit_button("Update requirements", type="primary"):
                if not genre:
                    notify("warning", "Choose at least one genre.")
                    st.rerun()
                ss.requirements = {
                    "genre": genre, "tone": tone, "setting": setting.strip(),
                    "rules": rules.strip(), "avoid": avoid.strip(),
                }
                notify("info", "Requirements saved. LoreSmith will follow them from now on.")
                st.rerun()
        if not req:
            st.caption("Save your requirements to start generating ideas.")
        st.divider()

        with st.expander("Settings", icon=":material/settings:"):
            st.markdown("**Appearance**")
            st.segmented_control("Theme", THEMES, key="theme", required=True, width="stretch",
                                 on_change=lambda: ss.update(theme_changed=True))
            st.markdown("**Model**")
            st.text_input("Gemini API key", type="password", key="api_key",
                          help="Free from Google AI Studio. Kept in this session only.")
            st.selectbox("Model", llm.CHAT_MODELS, key="model")
            st.slider("Temperature", 0.0, 2.0, step=0.1, key="temperature",
                      help="Higher values give more varied ideas.")
            st.toggle("Use my documents (RAG)", key="use_docs")
            st.slider("Passages retrieved (top-k)", 1, 8, key="top_k")
            st.toggle("Let the model use tools", key="use_tools")
        if ss.pop("theme_changed", False):
            apply_theme(ss.theme)

        st.metric("Saved entries", len(ss.lore))
        st.download_button(
            "Save project (.json)", data=json.dumps(project_dict(), indent=2),
            file_name=f"{re.sub(r'[^A-Za-z0-9_-]+', '_', ss.project_name) or 'project'}.json",
            mime="application/json", use_container_width=True,
        )
        st.file_uploader("Load project", type="json", key="uploader", on_change=load_project)


# --------------------------------------------------------------------------
# UI: chat tab
# --------------------------------------------------------------------------
def entry_form(prefix):
    with st.form(f"{prefix}_form", clear_on_submit=True):
        c1, c2 = st.columns([1, 2])
        category = c1.selectbox("Category", CATEGORIES, key=f"{prefix}_cat")
        title = c2.text_input("Title", key=f"{prefix}_title")
        text = st.text_area("Your lore", key=f"{prefix}_text", height=120)
        if st.form_submit_button("Add entry", type="primary"):
            if not title.strip() or not text.strip():
                notify("warning", "Add both a title and some text.")
            else:
                add_entry(category, title, text)
                notify("info", f"Added '{title.strip()}' to {category}.")
            st.rerun()


def render_assistant_body(msg):
    ss = st.session_state
    pre, options, post = parse_options(msg["content"])
    entry = parse_entry(msg["content"]) if not options else None

    if not options and not entry:
        st.markdown(msg["content"])
        return
    if entry:
        st.markdown(msg["content"])
        key = f"{msg['id']}_entry"
        if st.button("Save entry", key=f"{key}_btn", disabled=key in ss.saved_keys):
            add_entry(entry["category"], entry["title"], entry["text"])
            ss.saved_keys.add(key)
            notify("info", f"Saved '{entry['title']}' to {entry['category']}.")
            st.rerun()
        return

    if pre:
        st.markdown(pre)
    for o in options:
        key = f"{msg['id']}_{o['num']}"
        body = "\n\n".join(o["body"])
        with st.container(border=True):
            st.markdown(f"**Option {o['num']}: {o['title']}**")
            st.markdown(body)
            fallback = None if ss.save_category == AUTO_CATEGORY else ss.save_category
            category = fallback or option_category(o, body, None)
            st.caption(f"Category: {category}")
            c1, c2, c3, _ = st.columns([1, 1, 1.4, 4])
            saved = key in ss.saved_keys
            if c1.button("Saved" if saved else "Save", key=f"{key}_save", disabled=saved):
                add_entry(category, o["title"], body)
                ss.saved_keys.add(key)
                notify("info", f"Saved '{o['title']}' to {category}.")
                st.rerun()
            if c2.button("Expand", key=f"{key}_exp"):
                ss.pending_prompt = f"Expand Option {o['num']}: {o['title']}. Add more detail that fits my requirements."
                st.rerun()
            if c3.button("More like this", key=f"{key}_more"):
                ss.pending_prompt = f"Give me more options like Option {o['num']}: {o['title']}."
                st.rerun()
    if post:
        st.markdown(post)


def render_meta(msg):
    """Show which document passages and tools were behind a reply."""
    sources = msg.get("sources") or []
    calls = msg.get("tools") or []
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{s['source']}** · chunk {s['chunk'] + 1} · similarity {s['score']}")
                st.caption(s.get("text", ""))
    if calls:
        with st.expander(f"Tools used ({len(calls)})"):
            for c in calls:
                args = ", ".join(f"{k}={v!r}" for k, v in (c.get("args") or {}).items())
                st.code(f"{c['name']}({args})", language="python")


def render_message(msg):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
            return
        render_assistant_body(msg)
        render_meta(msg)


def run_quick_action():
    """Button callback: turn the chosen quick action into a message for the chat."""
    ss = st.session_state
    mode = ss.mode
    topic = (ss.get("quick_topic") or "").strip()
    if mode == "Find gaps":
        prompt = GAPS_PROMPT
    elif mode == "Check conflicts":
        prompt = CONFLICT_PROMPT
    elif mode == "Ask my documents":
        if not topic:
            notify("warning", "Type your question about your documents in the box first.")
            return
        prompt = topic
    elif mode == "Ask me questions":
        prompt = (f"Ask me guiding questions about: {topic}" if topic
                  else "Ask me guiding questions to develop my world further.")
    else:
        prompt = (f"Suggest ideas about: {topic}" if topic
                  else "Suggest ideas that fit my requirements and build on my lore bible.")
    ss.pending_prompt = prompt
    ss.quick_topic = ""


def quick_actions_panel():
    ss = st.session_state
    st.markdown("**Quick actions**")
    st.radio("Mode", MODES, key="mode", label_visibility="collapsed")
    if ss.mode in ("Suggest ideas", "Ask me questions", "Ask my documents"):
        st.text_input(
            "Topic or question" + (" (optional)" if ss.mode != "Ask my documents" else ""),
            key="quick_topic", placeholder="e.g. the guild's rivals",
        )
    st.button(f"Run: {ss.mode}", type="primary", use_container_width=True, on_click=run_quick_action)
    st.caption("The selected mode also applies to messages you type.")
    st.selectbox("Save new ideas to", [AUTO_CATEGORY] + CATEGORIES, key="save_category")


HERO_CARDS = [
    ("Suggest ideas", "auto_awesome", "Brainstorm options that fit your requirements"),
    ("Ask me questions", "edit_note", "Guiding questions to develop the world yourself"),
    ("Find gaps", "travel_explore", "See which parts of your world still need work"),
]


def start_mode(mode):
    """Card callback: switch to a mode and run it like a quick action."""
    st.session_state.mode = mode
    run_quick_action()


def hero():
    name = html.escape(st.session_state.project_name)
    st.html(f'<div class="lore-hero"><h1>Welcome to {name}</h1>'
            '<p>What part of your world shall we build today?</p></div>')
    with st.container(key="hero_cards", horizontal=True, horizontal_alignment="center", gap="medium"):
        for mode, icon, blurb in HERO_CARDS:
            with st.container(border=True, key=f"card_{icon}", width=230):
                st.html(f'<div class="lore-card"><span class="lore-icon">{icon}</span>'
                        f'<b>{mode}</b><small>{blurb}</small></div>')
                st.button(mode, key=f"cardbtn_{icon}", on_click=start_mode, args=(mode,))


def chat_tab():
    ss = st.session_state
    if not ss.messages and not ss.pending_prompt:
        hero()
    for msg in ss.messages:
        render_message(msg)

    if ss.pending_prompt:
        prompt, ss.pending_prompt = ss.pending_prompt, None
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("LoreSmith is thinking..."):
                handle_turn(prompt)
        st.rerun()

    with st.expander("+ Add my own entry"):
        entry_form("chat")
    with st.container(key="composer"):
        prompt = st.chat_input("Type your idea or request...")
        with st.container(horizontal=True, gap="small"):
            with st.popover("Quick actions", icon=":material/lightbulb:"):
                quick_actions_panel()
            with st.popover("Documents", icon=":material/attach_file:", help="Upload and manage documents"):
                docs_panel()
    if prompt:
        ss.pending_prompt = prompt
        st.rerun()


# --------------------------------------------------------------------------
# UI: lore bible tab
# --------------------------------------------------------------------------
def entry_card(e):
    ss = st.session_state
    with st.container(border=True):
        if ss.editing == e["id"]:
            others = [x["title"] for x in ss.lore if x["id"] != e["id"]]
            with st.form(f"edit_{e['id']}"):
                title = st.text_input("Title", value=e["title"])
                category = st.selectbox("Category", CATEGORIES, index=idx(CATEGORIES, e["category"]))
                text = st.text_area("Text", value=e["text"], height=160)
                connected = st.multiselect(
                    "Connected to", others, default=[c for c in e.get("connected", []) if c in others])
                c1, c2 = st.columns(2)
                if c1.form_submit_button("Save changes", type="primary"):
                    e.update(title=title.strip() or e["title"], category=category,
                             text=text.strip(), connected=connected)
                    ss.editing = None
                    st.rerun()
                if c2.form_submit_button("Cancel"):
                    ss.editing = None
                    st.rerun()
            return

        st.markdown(f"**{e['title']}**")
        st.markdown(e["text"])
        if e.get("connected"):
            st.caption("Connected to: " + ", ".join(e["connected"]))
        c1, c2, c3, _ = st.columns([1, 1, 1.5, 4])
        if c1.button("Edit", key=f"edit_{e['id']}"):
            ss.editing = e["id"]
            st.rerun()
        with c2.popover("Delete"):
            st.write("Delete this entry?")
            if st.button("Confirm delete", key=f"del_{e['id']}", type="primary"):
                delete_entry(e["id"])
                st.rerun()
        if c3.button("Expand with AI", key=f"ai_{e['id']}"):
            ss.pending_prompt = (
                f"Build on my saved entry '{e['title']}' ({e['category']}). "
                "Suggest options that extend it without contradicting it."
            )
            notify("info", "Sent to the chat. Open the Chat tab to see the options.")
            st.rerun()


def lore_tab():
    ss = st.session_state
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search", placeholder="Search entries...", label_visibility="collapsed")
    cat_filter = c2.selectbox("Filter", ["All categories"] + CATEGORIES, label_visibility="collapsed")

    shown = 0
    for category in CATEGORIES:
        if cat_filter != "All categories" and cat_filter != category:
            continue
        items = [
            e for e in ss.lore
            if e["category"] == category
            and (not query or query.lower() in (e["title"] + " " + e["text"]).lower())
        ]
        if not items:
            continue
        shown += len(items)
        with st.expander(f"{category} ({len(items)})", expanded=bool(query) or cat_filter != "All categories"):
            for e in items:
                entry_card(e)
    if not shown:
        st.info("Nothing here yet. Save an option from the chat, or add your own entry below.")
    with st.expander("+ Add new entry"):
        entry_form("lore")


# --------------------------------------------------------------------------
# UI: documents panel (RAG knowledge base), opened from the Documents button in Chat
# --------------------------------------------------------------------------
def docs_panel():
    ss = st.session_state
    kb = get_kb()
    st.caption(
        "Upload your own notes, outlines, or research. They are split into chunks, embedded with Gemini, "
        "and stored in a local vector database so the chatbot can answer from them."
    )
    files = st.file_uploader(
        "Upload documents", type=rag.SUPPORTED_TYPES, accept_multiple_files=True,
        key=f"docs_uploader_{ss.uploader_nonce}",
    )
    c1, c2 = st.columns(2)
    c1.slider("Chunk size (characters)", 200, 2000, step=50, key="chunk_size")
    c2.slider("Chunk overlap (characters)", 0, 400, step=20, key="chunk_overlap")

    if st.button("Index selected files", type="primary", disabled=not files):
        if kb.embedder is None:
            st.error("Add your Gemini API key under Settings in the sidebar first.")
        else:
            done, errors = [], []
            with st.spinner("Chunking, embedding, and indexing..."):
                for f in files:
                    try:
                        if f.size > rag.MAX_FILE_BYTES:
                            raise ValueError("file is larger than 5 MB")
                        text = rag.load_document(f.name, f.getvalue())
                        n = kb.add_document(f.name, text, ss.chunk_size, ss.chunk_overlap)
                        if n == 0:
                            raise ValueError("no text found (scanned PDFs are not supported)")
                        done.append(f"{f.name} ({n} chunks)")
                    except Exception as exc:
                        reason = describe_error(exc) if hasattr(exc, "code") else str(exc)
                        errors.append(f"{f.name}: {reason}")
            ss.uploader_nonce += 1
            parts = []
            if done:
                parts.append("Indexed " + ", ".join(done) + ".")
            if errors:
                parts.append("Skipped " + "; ".join(errors) + ".")
            notify("warning" if errors else "info", " ".join(parts))
            st.rerun()

    st.markdown("**Indexed documents**")
    docs = kb.list_documents()
    if not docs:
        st.info("No documents indexed yet.")
    for name, n in docs.items():
        a, b, c = st.columns([5, 2, 1.5])
        a.markdown(f"**{name}**")
        b.caption(f"{n} chunks")
        if c.button("Remove", key=f"rm_{name}"):
            kb.delete_document(name)
            notify("info", f"Removed {name}.")
            st.rerun()

    if docs:
        st.markdown("**Test retrieval**")
        q = st.text_input("Search your documents", placeholder="e.g. who founded the guild?")
        if q:
            if kb.embedder is None:
                st.error("Add your Gemini API key under Settings in the sidebar first.")
            else:
                try:
                    results = kb.search(q, ss.top_k)
                except Exception as exc:
                    st.error(describe_error(exc))
                    results = []
                for r in results:
                    with st.container(border=True):
                        st.markdown(f"**{r['source']}** · chunk {r['chunk'] + 1} · similarity {r['score']}")
                        st.write(r["text"])


# --------------------------------------------------------------------------
# UI: dashboard tab
# --------------------------------------------------------------------------
def dashboard_tab():
    import pandas as pd

    ss = st.session_state
    kb = get_kb()
    docs = kb.list_documents()
    counts = {c: sum(1 for e in ss.lore if e["category"] == c) for c in CATEGORIES}
    covered = sum(1 for n in counts.values() if n)
    user_msgs = [m for m in ss.messages if m["role"] == "user"]
    replies = [m for m in ss.messages if m["role"] == "assistant"]

    st.subheader(ss.project_name)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Saved entries", len(ss.lore))
    c2.metric("Categories covered", f"{covered} / {len(CATEGORIES)}")
    c3.metric("Documents indexed", len(docs))
    c4.metric("Messages sent", len(user_msgs))

    left, right = st.columns(2)
    with left:
        st.markdown("**Requirements**")
        r = ss.requirements
        if not r:
            st.info("No requirements saved yet. Set them in the sidebar.")
        else:
            with st.container(border=True):
                genres = genres_of(r)
                st.markdown("**Genres**")
                if genres:
                    st.markdown(" ".join(
                        f":{BADGE_COLORS[i % len(BADGE_COLORS)]}-badge[{g}]" for i, g in enumerate(genres)))
                st.markdown(f"**Tone:** {r.get('tone', '')}")
                st.markdown(f"**Setting:** {r.get('setting') or 'not specified'}")
                st.markdown(f"**World rules:** {r.get('rules') or 'none given'}")
                st.markdown(f"**Do NOT include:** {r.get('avoid') or 'nothing specified'}")

        st.markdown("**Recent lore entries**")
        if not ss.lore:
            st.caption("Nothing saved yet.")
        for e in reversed(ss.lore[-5:]):
            st.markdown(f"- **{e['title']}** ({e['category']})")

    with right:
        st.markdown("**Entries by category**")
        if ss.lore:
            st.bar_chart(pd.Series(counts, name="Entries"), height=260)
            empty = [c for c, n in counts.items() if not n]
            if empty:
                st.caption("Still empty: " + ", ".join(empty))
        else:
            st.caption("The chart appears once you save an entry.")

    st.markdown("**Documents**")
    if docs:
        st.dataframe(
            pd.DataFrame({"Document": list(docs), "Chunks": list(docs.values())}),
            hide_index=True, use_container_width=True,
        )
    else:
        st.caption("No documents indexed yet.")


# --------------------------------------------------------------------------
# UI: export tab
# --------------------------------------------------------------------------
def build_markdown(categories):
    ss = st.session_state
    out = [f"# {ss.project_name}: Lore Bible", ""]
    for category in CATEGORIES:
        if category not in categories:
            continue
        items = [e for e in ss.lore if e["category"] == category]
        if not items:
            continue
        out += [f"## {category}", ""]
        for e in items:
            out += [f"### {e['title']}", "", e["text"], ""]
            if e.get("connected"):
                out += [f"*Connected to: {', '.join(e['connected'])}*", ""]
    return "\n".join(out).strip() + "\n"


def chat_markdown():
    ss = st.session_state
    out = [f"# {ss.project_name}: Chat history", ""]
    for m in ss.messages:
        out += [f"**{'You' if m['role'] == 'user' else 'LoreSmith'}:**", "", m["content"], ""]
        if m.get("sources"):
            out += ["*Sources: " + ", ".join(sorted({s["source"] for s in m["sources"]})) + "*", ""]
        if m.get("tools"):
            out += ["*Tools used: " + ", ".join(t["name"] for t in m["tools"]) + "*", ""]
    return "\n".join(out).strip() + "\n"


def to_plain_text(md):
    md = re.sub(r"^#{1,6}\s*", "", md, flags=re.M)
    return re.sub(r"\*{1,2}", "", md)


def to_pdf(md):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    sizes = {"# ": 18, "## ": 14, "### ": 12}
    for raw in md.splitlines():
        line = raw
        size, style = 11, ""
        for prefix, s in sizes.items():
            if raw.startswith(prefix):
                line, size, style = raw[len(prefix):], s, "B"
                break
        line = re.sub(r"\*{1,2}", "", line).encode("latin-1", "replace").decode("latin-1")
        if not line.strip():
            pdf.ln(4)
            continue
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, size * 0.55, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def export_tab():
    ss = st.session_state
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", ss.project_name) or "lore_bible"

    st.subheader("Lore bible")
    used = [c for c in CATEGORIES if any(e["category"] == c for e in ss.lore)]
    if not used:
        st.info("Your lore bible is empty. Save some entries first.")
    else:
        chosen = st.multiselect("Choose categories", used, default=used)
        fmt = st.radio("Format", ["Markdown", "TXT", "PDF"], horizontal=True)
        md = build_markdown(chosen)
        if fmt == "Markdown":
            st.download_button("Download Lore Bible", md, f"{base}.md", "text/markdown", type="primary")
        elif fmt == "TXT":
            st.download_button("Download Lore Bible", to_plain_text(md), f"{base}.txt", "text/plain", type="primary")
        else:
            try:
                st.download_button("Download Lore Bible", to_pdf(md), f"{base}.pdf", "application/pdf", type="primary")
            except Exception:
                st.warning("PDF export needs the fpdf2 package (pip install fpdf2).")
        st.caption("Preview")
        st.code(md, language="markdown")

    st.subheader("Chat history")
    if not ss.messages:
        st.info("No chat history yet.")
    else:
        c1, c2 = st.columns(2)
        c1.download_button("Download chat (.md)", chat_markdown(), f"{base}_chat.md", "text/markdown",
                           use_container_width=True)
        c2.download_button("Download chat (.json)", json.dumps(ss.messages, indent=2), f"{base}_chat.json",
                           "application/json", use_container_width=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon=None, layout="wide")
    init_state()
    apply_style()
    sidebar()
    show_notice()
    tab_chat, tab_dash, tab_lore, tab_export = st.tabs([
        ":material/chat_bubble: Chat", ":material/space_dashboard: Dashboard",
        ":material/menu_book: Lore Bible", ":material/ios_share: Export"])
    with tab_chat:
        chat_tab()
    with tab_dash:
        dashboard_tab()
    with tab_lore:
        lore_tab()
    with tab_export:
        export_tab()


main()
