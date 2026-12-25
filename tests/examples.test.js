const {test} = require('node:test');
const assert = require('node:assert/strict');
const {catalog, replay} = require('../frontend/example.js');

const zh = (chinese, english) => chinese;
const en = (chinese, english) => english;
const keywords = [
  ['咖啡', 'coffee'],
  ['小雨', 'Xiaoyu'],
  ['注册', 'signup']
];

test('the first example matches the coffee shop walkthrough', () => {
  const examples = catalog(en);
  assert.deepEqual(examples.map(item => item.id), ['coffee', 'education', 'career']);
  const coffee = replay(examples[0], en);
  assert.deepEqual(coffee.people.map(p => p.role), ['Host', 'Founder', 'Finance', 'Marketing']);
  assert.deepEqual([...new Set(coffee.messages.filter(m => m.isHost != null).map(m => m.demoModel))],
    ['Qwen', 'Llama', 'DeepSeek', 'Gemma']);
  const question = coffee.messages.find(m => m.type === 'user');
  assert.match(question.content, /pop-up/);
  assert.equal(question.target, coffee.people[3].id);
  const answer = coffee.messages.find(m => m.quote_id === question.id);
  assert.equal(answer.speakerId, question.target);
  assert.match(answer.content, /five weekday mornings/);
  assert.match(coffee.summary, /stamp cards/);
});

for (const [language, L] of [['zh', zh], ['en', en]]) {
  test(language + ' examples have independent panels, agendas, summaries and valid quotes', () => {
    const ids = new Set();
    for (const [i, example] of catalog(L).entries()) {
      const {people, messages, summary, agenda} = replay(example, L);
      assert.equal(people.length, 4);
      assert.equal(new Set(people.map(p => p.name)).size, 4);
      assert.equal(people.filter(p => p.is_leader).length, 1);
      assert.equal(agenda.sections.length, 3);
      assert.equal(summary.match(/^## /gm).length, 3);
      const keyword = L(...keywords[i]);
      assert.ok(summary.includes(keyword), example.id + ' summary lacks ' + keyword);
      assert.ok(messages.some(m => m.content.includes(keyword)), example.id + ' discussion lacks ' + keyword);
      if (language === 'en') assert.doesNotMatch(JSON.stringify(example), /[\u4e00-\u9fff]/);
      const byId = new Map();
      for (const m of messages) {
        assert.ok(!ids.has(m.id));
        ids.add(m.id);
        if (m.type === 'agent') {
          const speaker = people.find(p => p.id === m.speakerId);
          assert.equal(m.name, speaker.name);
          assert.equal(speaker.is_leader, m.isHost);
        }
        if (m.type === 'user') assert.ok(people.some(p => !p.is_leader && p.id === m.target));
        if (m.quote_id) assert.equal(byId.get(m.quote_id)?.index, m.index);
        if (m.type !== 'section_start') assert.equal(m.section, agenda.sections[m.index].title);
        byId.set(m.id, m);
      }
      for (const [index, section] of agenda.sections.entries()) {
        assert.ok(section.title);
        assert.ok(messages.some(m => m.index === index && m.type === 'agent'));
      }
    }
  });
}

test('opening a replay again creates new data without connection details', () => {
  for (const example of catalog(zh)) {
    const first = replay(example, zh);
    const clean = replay(example, zh);
    assert.deepEqual(first, clean);
    first.people[1].name = 'changed';
    first.messages[1].content = 'changed';
    first.agenda.sections[0].title = 'changed';
    assert.deepEqual(replay(example, zh), clean);
    for (const person of clean.people) {
      for (const key of ['model', 'model_config', 'profileId', 'apiKey', 'baseUrl', 'caption']) {
        assert.equal(key in person, false);
      }
    }
  }
});
