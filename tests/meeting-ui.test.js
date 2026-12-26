const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

// Run the app's setup and transport logic offline, without a browser or CDN.
function setup(fetch) {
  let app;
  const watchers = new Map();
  const context = vm.createContext({
    fetch, crypto, AbortController, URLSearchParams, TextDecoder, console,
    WebSocket: class { close() {} },
    setTimeout: (callback, ms) => setTimeout(callback, ms).unref(), clearTimeout,
    localStorage: {getItem: () => null, setItem: () => {}},
    RoomIcon: {}, Portrait: {}, RoomTable: {}, RoundtableArt: {},
    useRoster: () => ({people: [], infer: () => 0}),
    Vue: {
      createApp: config => ({mount: () => {app = config.setup();}}),
      ref: value => ({value}), reactive: obj => obj, onMounted: () => {},
      computed: fn => Object.defineProperty({}, 'value', typeof fn === 'function' ? {get:fn} : fn),
      nextTick: fn => fn(), watch: (ref, fn) => watchers.set(ref, fn)
    }
  });
  for (const file of ['i18n.js', 'model-profiles.js', 'example.js', 'app.js']) {
    vm.runInContext(readFileSync(join(__dirname, '..', 'frontend', file), 'utf8'), context, {filename:file});
  }
  return {app, search(q) {app.search.value = q; watchers.get(app.search)();}};
}

test('archive loads older pages and ignores late responses after search changes', async () => {
  const rows = Array.from({length:53}, (_, id) => ({id}));
  let release;
  const {app, search} = setup(async url => {
    const params = new URL(url).searchParams;
    const offset = Number(params.get('offset'));
    const q = params.get('q');
    if (q === 'outdated') await new Promise(resolve => {release = resolve;});
    return Response.json(q === '早期 & 会议' ? [rows[52]] : rows.slice(offset, offset + Number(params.get('limit'))));
  });
  await app.loadSessions();
  assert.equal(app.sessions.value.length, 3);
  app.navigate('history');
  await app.loadSessions();
  assert.equal(app.sessions.value.length, 50);
  assert.ok(app.hasMoreHistory.value);
  await app.loadSessions(true);
  assert.deepEqual(Array.from(app.sessions.value, row => row.id), rows.map(r => r.id));
  assert.equal(app.hasMoreHistory.value, false);
  search('outdated');
  const stale = app.loadSessions();
  search('早期 & 会议');
  await app.loadSessions();
  release();
  await stale;
  assert.deepEqual(Array.from(app.sessions.value, row => row.id), [52]);
});

function sse(event, data) {
  return 'event: ' + event + '\ndata: ' + JSON.stringify(data) + '\n\n';
}

async function agenda(response) {
  const {app} = setup(async url => {
    if(url.endsWith('/history/one')) return Response.json({
      id:'one', topic:'成本', state:'agenda_confirming', host_config:{name:'Host'},
      guests_config:[{id:'A',name:'A'}], agenda:{sections:[]}, history:[]
    });
    if(url.endsWith('/resume/stream'))return new Response(sse('state_change',{state:'agenda_confirming'}));
    if(url.endsWith('/host/chat'))return new Response(response);
    throw new Error(url);
  });
  await app.viewSession({id:'one'});
  await app.resumeDiscussion();
  assert.equal(app.stage.value, 'agenda');
  app.inputValue.value = '请确认';
  await app.submit();
  return app;
}

test('agenda bookmarks and quotes use committed message IDs and text', async () => {
  const app = await agenda(sse('host_chat', {chunk:'同意 [NEED_REGENERATE]'}) +
    sse('host_chat_done', {question_id:'question', reply_id:'reply', content:'同意'}));
  const [question, reply] = app.visibleMessages.value.slice(-2);
  assert.equal(question.id, 'question');
  assert.equal(reply.id, 'reply');
  assert.equal(reply.reply_to, question.id);
  assert.equal(reply.content, '同意');
  assert.equal(reply.streaming, false);
  app.toggleSaved(reply.id);
  assert.equal(app.savedSpeeches.value[0].id, 'reply');
});

test('unfinished agenda chat restores the draft and leaves no quotable partial answer', async () => {
  const app = await agenda(sse('host_chat', {chunk:'半句'}));
  assert.equal(app.inputValue.value, '请确认');
  assert.equal(app.visibleMessages.value.filter(m => m.phase === 'agenda_chat').length, 0);
  assert.equal(app.isDiscussing.value, false);
});

test('an interrupted summary stops streaming and retry displays the saved report', async () => {
  const start = sse('state_change', {state:'summary'});
  const replies = [
    start + sse('message_start', {id:'m', speaker_type:'host', speaker_id:'host', speaker_name:'Host'}) +
      sse('token', {id:'m', token:'半句'}),
    start + sse('report_done', {report:'完整纪要'}) + sse('state_change', {state:'ended'})
  ];
  const {app} = setup(async () => new Response(replies.shift()));
  app.meetingState.value = 'audience_qa';
  await app.summarize();
  assert.equal(app.meetingState.value, 'audience_qa');
  assert.equal(app.summaryContent.value, '');
  assert.equal(app.visibleMessages.value[0].streaming, false);
  assert.equal(app.visibleMessages.value[0].failed, true);
  await app.summarize();
  assert.equal(app.summaryContent.value, '完整纪要');
  assert.equal(app.reportOpen.value, true);
});
