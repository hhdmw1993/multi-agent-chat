// Each saved connection has its own identity. Keys never belong to a seat or persona.
const ModelProfiles = (() => {
  function initialize(profiles) {
    const ids = new Set();
    return profiles.map(profile => {
      let id = profile.profileId;
      if (!id || ids.has(id)) id = crypto.randomUUID();
      ids.add(id);
      return {...profile,profileId:id};
    });
  }

  const endpoint = value => (value||'').trim().replace(/\/+$/, '');
  function indexFor(profiles, person) {
    const config = person.model_config || person;
    const id = person.profileId || config.profileId;
    if (id) return profiles.findIndex(p => p.profileId === id);
    // Legacy meetings did not record a profile id. Never guess between accounts.
    const model = config.model || person.model;
    if (!model) return -1;
    const matches = profiles.filter(p => p.model === model &&
      (!config.platform || config.platform === p.platform) &&
      (!config.baseUrl || endpoint(config.baseUrl) === endpoint(p.baseUrl)));
    return matches.length === 1 ? profiles.indexOf(matches[0]) : -1;
  }

  function assign(person, profile) {
    delete person.model_config;
    person.profileId = profile?.profileId || '';
    person.modelLabel = profile?.label || '';
    person.platform = profile?.platform || '';
    person.model = profile?.model || '';
    person.baseUrl = profile?.baseUrl || '';
  }

  return {initialize, indexFor, assign};
})();
if (typeof module !== 'undefined') module.exports = ModelProfiles;
