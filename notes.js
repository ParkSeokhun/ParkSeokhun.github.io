// Study notes: each note is a Markdown file in notes/, listed in notes/list.json.

function parseNote(text) {
  const m = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  const meta = {};
  if (!m) return { meta, body: text };
  for (const line of m[1].split('\n')) {
    const i = line.indexOf(':');
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^(["'])(.*)\1$/, '$2');
  }
  return { meta, body: m[2] };
}

async function loadNote(name) {
  const r = await fetch('notes/' + encodeURIComponent(name) + '.md', { cache: 'no-cache' });
  if (!r.ok) throw new Error('note not found: ' + name);
  return { name, ...parseNote(await r.text()) };
}

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

// notes.html: newest first, grouped by category
async function showNoteList() {
  const box = document.getElementById('note-list');
  try {
    const r = await fetch('notes/list.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error('list.json: ' + r.status);
    const results = await Promise.allSettled((await r.json()).map(loadNote));
    results.filter(x => x.status === 'rejected').forEach(x => console.error(x.reason));
    const notes = results.filter(x => x.status === 'fulfilled').map(x => x.value)
      .sort((a, b) => (b.meta.date || '').localeCompare(a.meta.date || ''));
    if (!notes.length) { box.append(el('p', 'No notes yet.', 'empty')); return; }
    const groups = new Map();
    for (const n of notes) {
      const c = n.meta.category || 'Other';
      if (!groups.has(c)) groups.set(c, []);
      groups.get(c).push(n);
    }
    for (const [category, items] of groups) {
      box.append(el('h2', category, 'group'));
      const ul = el('ul', '', 'note-items');
      for (const n of items) {
        const li = el('li'), div = el('div'), a = el('a', n.meta.title || n.name);
        a.href = 'note.html?p=' + encodeURIComponent(n.name);
        div.append(a);
        if (n.meta.summary) div.append(el('p', n.meta.summary));
        li.append(el('time', n.meta.date), div);
        ul.append(li);
      }
      box.append(ul);
    }
  } catch (e) {
    console.error(e);
    box.append(el('p', 'The notes could not be loaded. Please try again later.', 'empty'));
  }
}

// note.html?p=<file name without .md>
async function showNote() {
  const title = document.getElementById('note-title');
  const name = new URLSearchParams(location.search).get('p') || '';
  let note;
  try {
    if (!/^[\p{L}\p{N}_-]+$/u.test(name)) throw new Error('bad note name');
    note = await loadNote(name);
  } catch (e) {
    console.error(e);
    title.textContent = 'Note not found';
    return;
  }
  title.textContent = note.meta.title || name;
  document.title = title.textContent + ' · Seokhun Park';
  document.getElementById('note-meta').textContent = [note.meta.date, note.meta.category].filter(Boolean).join(' · ');

  // Math is tokenised before Markdown, so _, *, \ and | inside formulas are safe.
  const tex = t => katex.renderToString(t.text, { displayMode: t.display, throwOnError: false });
  marked.use({ extensions: [
    { name: 'mathBlock', level: 'block',
      start: src => { const i = src.search(/\n {0,3}\$\$/); return i < 0 ? undefined : i + 1; },
      tokenizer(src) {
        const m = src.match(/^ {0,3}\$\$([\s\S]+?)\$\$[ \t]*(?:\n+|$)/);
        if (m) return { type: 'mathBlock', raw: m[0], text: m[1].trim(), display: true };
      },
      renderer: tex },
    { name: 'mathInline', level: 'inline',
      start: src => { const i = src.indexOf('$'); return i < 0 ? undefined : i; },
      tokenizer(src) {
        let m = src.match(/^\$\$([\s\S]+?)\$\$/);
        if (m) return { type: 'mathInline', raw: m[0], text: m[1].trim(), display: true };
        m = src.match(/^\$(?!\s)((?:\\[\s\S]|[^\\$])+?)\$(?!\d)/);
        if (m && !/\s$/.test(m[1])) return { type: 'mathInline', raw: m[0], text: m[1], display: false };
      },
      renderer: tex },
  ] });
  document.getElementById('note-body').innerHTML = marked.parse(note.body);
}
