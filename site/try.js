'use strict';

(() => {
  if (typeof RoundtableExamples === 'undefined') return;

  const byId = id => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  let chinese = (params.get('lang') || navigator.language).toLowerCase().startsWith('zh');
  const L = (zh, en) => chinese ? zh : en;
  let examples = RoundtableExamples.catalog(L);
  let current = examples.find(item => item.id === params.get('case')) || examples[0];
  let replay;
  let chapter = 0;
  let showingNotes = false;
  // The shared catalog gives each turn a stable, language-independent, case-specific ID.
  const saved = new Set();
  const revealed = new Set();

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function button(className, label, action) {
    const node = el('button', className, label);
    node.type = 'button';
    node.addEventListener('click', action);
    return node;
  }

  const icons = {
    coffee: 'M3 9h14v5a6 6 0 0 1-6 6H9a6 6 0 0 1-6-6V9Zm14 1h2a3 3 0 0 1 0 6h-2M6 2v3m4-3v3m4-3v3',
    book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
    case: 'M9 6V3h6v3M2 6h20v14H2ZM2 12q10 4 20 0M12 13v3',
    bookmark: 'M6 3h12v18l-6-4-6 4Z',
    quote: 'M9 5 3 11l6 6M3 11h10q8 0 8 8',
    notes: 'M5 3h14v18H5ZM3 8h4m-4 8h4m3-8h5m-5 4h5m-5 4h3',
    arrow: 'M3 12h18m-7-7 7 7-7 7',
    download: 'M12 3v12m-5-5 5 5 5-5M3 16v5h18v-5'
  };
  function icon(name) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const path = document.createElementNS(svg.namespaceURI, 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', icons[name]);
    svg.append(path);
    return svg;
  }

  const plain = text => text.replaceAll('**', '');
  const author = m => m.name || L('我', 'You');
  const savedTurns = () => replay.messages.filter(m => saved.has(m.id));

  function showCases() {
    byId('examples-title').textContent = L('示例会谈', 'Example meetings');
    byId('examples').replaceChildren(...examples.map(item => {
      const link = el('a', 'choice');
      link.href = './try.html?lang=' + (chinese ? 'zh' : 'en') + '&case=' + item.id;
      const name = el('strong', '', item.label);
      name.prepend(icon(item.icon));
      link.append(name, el('span', '', item.title));
      link.title = item.title;
      if (item === current) link.setAttribute('aria-current', 'page');
      link.addEventListener('click', event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        current = item;
        chapter = 0;
        showingNotes = false;
        loadMeeting();
      });
      return link;
    }));
  }

  function updateNotesButton() {
    const count = savedTurns().length;
    byId('notes').replaceChildren(icon(showingNotes ? 'quote' : 'notes'),
      showingNotes ? L('返回讨论', 'Back to discussion')
        : L('查看纪要', 'View notes') + (count ? ' · ' + count : ''));
    byId('notes').setAttribute('aria-pressed', String(showingNotes));
  }

  function jump(message) {
    if (showingNotes || chapter !== message.index) {
      showingNotes = false;
      chapter = message.index;
      render(false);
    }
    const target = byId(message.id);
    target.focus({preventScroll: true});
    target.scrollIntoView({block: 'nearest'});
  }

  function quote(message) {
    const link = button('quote', '', () => jump(message));
    const text = author(message) + ' · ' + plain(message.content);
    link.append(icon('quote'), el('span', '', text));
    link.title = text;
    return link;
  }

  function bookmark(message) {
    const save = button('bookmark', '', () => {
      if (saved.has(message.id)) saved.delete(message.id);
      else saved.add(message.id);
      update();
      updateNotesButton();
    });
    function update() {
      save.setAttribute('aria-pressed', String(saved.has(message.id)));
      save.title = saved.has(message.id) ? L('取消收藏', 'Remove bookmark') : L('收藏到纪要', 'Save to notes');
      save.setAttribute('aria-label', save.title + ' · ' + message.name);
    }
    save.append(icon('bookmark'));
    update();
    return save;
  }

  function speech(m) {
    const row = el('article', 'speech');
    row.id = m.id;
    row.tabIndex = -1;
    const body = el('div', 'words');
    const meta = el('div', 'byline');
    if (m.type === 'agent') {
      const person = replay.people.find(p => p.id === m.speakerId);
      const avatar = el('span', 'portrait', person.name[0]);
      if (typeof RoundtableArt !== 'undefined') {
        const img = el('img');
        img.src = RoundtableArt.faces[person.face];
        img.alt = '';
        avatar.replaceChildren(img);
      }
      avatar.setAttribute('aria-hidden', 'true');
      row.append(avatar);
      meta.append(el('strong', '', person.name), el('span', 'role', person.role));
      if (m.demoModel) meta.append(el('span', 'model', m.demoModel));
      meta.append(el('time', '', m.time), bookmark(m));
    } else {
      row.classList.add('question');
      const guest = replay.people.find(p => p.id === m.target);
      meta.append(el('strong', '', L('预设追问', 'Sample question') + ' → ' + guest.name));
    }
    body.append(meta);
    if (m.quote_id) body.append(quote(replay.messages.find(turn => turn.id === m.quote_id)));
    const text = el('p');
    m.content.split('**').forEach((part, i) => text.append(i % 2 ? el('strong', '', part) : part));
    body.append(text);
    row.append(body);
    return row;
  }

  function discussion() {
    const section = replay.messages.filter(m => m.index === chapter && m.type !== 'section_start');
    for (const message of section) {
      byId('content').append(speech(message));
      if (message.type === 'user' && !revealed.has(message.id)) {
        const response = section.find(m => m.quote_id === message.id);
        if (response) {
          const reveal = button('reveal', L('查看' + response.name + '的回答', 'See the reply from ' + response.name), () => {
            revealed.add(message.id);
            render(false);
            jump(response);
          });
          reveal.append(icon('arrow'));
          byId(message.id).querySelector('.words').append(reveal);
          break;
        }
      }
    }
    if (chapter > 0) {
      const prev = button('previous', L('上一节', 'Previous'), () => go(chapter - 1));
      prev.prepend(icon('arrow'));
      byId('controls').append(prev);
    }
    const next = current.sections[chapter + 1];
    const advance = button('button advance', next ? L('下一节', 'Next') + ' · ' + next.title : L('查看纪要', 'View notes'),
      () => next ? go(chapter + 1) : toggleNotes());
    advance.append(icon('arrow'));
    byId('controls').append(advance);
  }

  function download(transcript) {
    const rows = [L('【示例回放】', '[Scripted example] ') + current.title,
      replay.people.map(person => person.name + ' · ' + person.role).join(' / ')];
    if (transcript) {
      for (const m of replay.messages) {
        rows.push(m.type === 'section_start' ? '## ' + m.content : author(m) + ' · ' + plain(m.content));
      }
    } else {
      rows.push(replay.summary);
      if (savedTurns().length) rows.push(L('## 收藏的发言', '## Saved excerpts'),
        ...savedTurns().map(m => author(m) + ' · ' + plain(m.content)));
    }
    const url = URL.createObjectURL(new Blob([rows.join('\n\n')], {type: 'text/plain;charset=utf-8'}));
    const link = el('a');
    link.href = url;
    link.download = 'Multi-Chat-' + current.id + '-' + (transcript ? L('全文', 'transcript') : L('纪要', 'notes')) + '.txt';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  function notes() {
    const report = el('section', 'report');
    report.append(el('h2', '', L('会谈纪要', 'Meeting notes')));
    for (const part of replay.summary.split(/^## /m).filter(Boolean)) {
      const [heading, ...lines] = part.trim().split('\n');
      report.append(el('h3', '', heading), el('p', '', lines.join('\n')));
    }
    if (savedTurns().length) {
      report.append(el('h3', '', L('收藏的发言', 'Saved excerpts')),
        el('p', 'hint', L('刷新或关闭页面会清空收藏，导出纪要可保留这些发言。',
          'Export the notes to keep these excerpts before refreshing or closing the page.')),
        ...savedTurns().map(quote));
    }
    byId('content').append(report);
    const transcript = button('transcript', L('导出全文', 'Transcript'), () => download(true));
    const summary = button('button', L('导出纪要', 'Export notes'), () => download(false));
    transcript.prepend(icon('download'));
    summary.prepend(icon('download'));
    byId('controls').append(transcript, summary);
  }

  function render(focus = true) {
    updateNotesButton();
    byId('agenda').replaceChildren(...current.sections.map((section, i) => {
      const step = button('step', section.title, () => go(i));
      step.prepend(el('span', '', String(i + 1)));
      if (!showingNotes && i === chapter) step.setAttribute('aria-current', 'step');
      return step;
    }));
    byId('content').replaceChildren();
    byId('controls').replaceChildren();
    if (showingNotes) notes();
    else discussion();
    if (focus) {
      const heading = byId('topic');
      heading.focus({preventScroll: true});
      window.scrollTo(0, 0);
    }
  }

  function go(index) {
    showingNotes = false;
    chapter = index;
    render();
  }

  function toggleNotes() {
    showingNotes = !showingNotes;
    render();
  }

  function loadMeeting(focus = true) {
    replay = RoundtableExamples.replay(current, L);
    document.documentElement.lang = chinese ? 'zh-CN' : 'en';
    document.title = current.title + ' · Multi-Chat';
    byId('language').lang = chinese ? 'en' : 'zh-CN';
    byId('language').textContent = L('EN', '中文');
    byId('local').textContent = L('本机运行', 'Run locally');
    byId('mode').textContent = L('示例回放 · 未调用模型', 'Scripted · No model calls');
    byId('topic').textContent = current.title;
    byId('agenda').setAttribute('aria-label', L('讨论议程', 'Agenda'));
    showCases();
    render(focus);
    const url = byId('examples').querySelector('[aria-current]').href;
    if (location.protocol !== 'file:' && location.href !== url) history.replaceState(null, '', url);
  }

  byId('language').addEventListener('click', () => {
    chinese = !chinese;
    examples = RoundtableExamples.catalog(L);
    const id = current.id;
    current = examples.find(item => item.id === id);
    loadMeeting();
  });
  byId('notes').addEventListener('click', toggleNotes);
  if (typeof RoundtableArt !== 'undefined') {
    byId('scene').src = RoundtableArt.scene;
    byId('scene').hidden = false;
  }
  loadMeeting(false);
  byId('fallback').hidden = true;
  byId('meeting').hidden = false;
})();
