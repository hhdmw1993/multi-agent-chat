// Run with: node --test tests/model-profiles.test.js
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {initialize, indexFor, assign} = require('../frontend/model-profiles.js');

const service = {platform:'custom', model:'same-model', baseUrl:'https://example.org/v1'};
const accounts = [
  {...service, label:'Research', apiKey:'example-a'},
  {...service, label:'Editorial', apiKey:'example-b'}
];

test('upgrading profiles adds stable ids without changing connection data', () => {
  const profiles = initialize(accounts);
  assert.notEqual(profiles[0].profileId, profiles[1].profileId);
  assert.deepEqual(initialize(profiles), profiles);
  assert.deepEqual(profiles.map(({profileId, ...fields})=>fields), accounts);
});

test('identical model names and endpoints do not collapse different accounts', () => {
  const profiles = initialize(accounts);
  const host = {}, guest = {};
  assign(host, profiles[0]);
  assign(guest, profiles[1]);
  assert.equal(indexFor(profiles,host),0);
  assert.equal(indexFor(profiles,guest),1);
  assert.equal('apiKey' in guest,false);
  assert.equal(indexFor(profiles,{model_config:{...service,profileId:guest.profileId}}),1);
  assert.equal(indexFor(profiles.reverse(),guest),0);
  assert.equal(indexFor([profiles[1]],guest),-1);
});

test('an old archive can match a unique connection, never an ambiguous one', () => {
  const entry={model_config:{...service,baseUrl:service.baseUrl+'/'}};
  assert.equal(indexFor(accounts,entry),-1);
  assert.equal(indexFor([accounts[0]],entry),0);
  assert.equal(indexFor([accounts[0]],{}),-1);
  assert.equal(indexFor(accounts,{model_config:{...service,profileId:'deleted'}}),-1);
});

test('changing one seat leaves the other assignments and original archive alone', () => {
  const profiles = initialize(accounts);
  const guest = {model_config:{...service,profileId:profiles[0].profileId}};
  const host = {...guest};
  assign(guest, profiles[1]);
  assert.equal(indexFor(profiles,host),0);
  assert.equal(indexFor(profiles,guest),1);
  assign(guest, null);
  assert.equal(indexFor(profiles,guest),-1);
});
