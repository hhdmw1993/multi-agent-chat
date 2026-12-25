// Presets are local and editable. Credentials never belong in a saved persona.
function useRoster({ L, leader, guests, models, modelIndexFor, topic }) {
  const { ref, computed, reactive } = Vue;
  const storageKey = 'multi-chat-personas-v1';
  const samples = [
    ['book', L('教育研讨','Teaching'), L('AI 师训，先教工具还是先教判断？','Should AI training start with tools or critical thinking?')],
    ['case', L('商业决策','Business'), L('第一期 AI 师训，做公开课还是小班课？','Should we pilot an open lecture or a small workshop?')],
    ['chat', L('观点辩论','Debate'), L('学生用 AI 润色作文，老师该怎么评分？','How should teachers assess AI-assisted writing?')]
  ];
  const names = ['苏禾','林知夏','陈砚','周遥','陆川','程言','许清','宋明月'];
  const colors = ['#897458','#487461','#58768a','#b86d47','#756568','#53725c','#4f7597','#975449'];
  function preset(index, title, description, host = false) {
    return {
      name:names[index], face:index, color:colors[index], role:title, is_leader:host,
      role_prompt: title + (L('。',' — ')) + description, description
    };
  }
  const hosts = [
    preset(0,L('主持人','Host'),L('串联不同意见，梳理共识与分歧。','Connect ideas and clarify the main points of disagreement.'),true),
    preset(4,L('主持人','Host'),L('针对关键假设追问，邀请嘉宾相互回应。','Test assumptions and encourage the guests to address each other.'),true)
  ];
  const packs = [
    [
      preset(1,L('小学语文教师','Teacher'),L('从真实的备课任务出发，关注老师能带走什么。','Start with everyday lesson planning and the needs of teachers.')),
      preset(2,L('教育研究者','Researcher'),L('审视教学假设，追问观点背后的证据。','Examine the evidence behind teaching assumptions.')),
      preset(3,L('课程设计师','Course designer'),L('把不同意见转化为可以试教的课堂活动。','Turn different views into a practical classroom activity.')),
      preset(5,L('一线班主任','Class teacher'),L('从学生的实际反应、时间和负担评估教学安排。','Consider workload, time and student responses.')),
      preset(6,L('教研员','Learning specialist'),L('从学习目标和课堂表现判断培训效果。','Evaluate outcomes against learning goals.')),
      preset(7,L('师训讲师','Teacher trainer'),L('站在参训者一侧，设计能独立复用的练习。','Design exercises teachers can repeat independently.'))
    ],[
      preset(5,L('创业者','Founder'),L('比较成本、试错速度与可持续的收入来源。','Consider costs, speed of learning and revenue.')),
      preset(6,L('客户代表','Customer'),L('从实际需求、预算和采购条件审视方案。','Examine demand, budget and purchasing conditions.')),
      preset(7,L('运营负责人','Operations lead'),L('设计小规模试点，明确下一步验证目标。','Design a small pilot with measurable goals.')),
      preset(3,L('产品经理','Product lead'),L('判断谁会为哪项价值付费。','Identify who pays for which value.')),
      preset(2,L('财务分析师','Analyst'),L('区分已知数据与预测，检验关键成本假设。','Distinguish forecasts from actual costs and test key assumptions.')),
      preset(1,L('项目经理','Project lead'),L('评估团队资源、交付风险和时间安排。','Assess delivery risks, staffing and timing.'))
    ],[
      preset(1,L('正方代表','Advocate'),L('提出最有说服力的支持理由，解释成立条件。','Build the strongest case for the proposal and its conditions.')),
      preset(6,L('反方代表','Challenger'),L('寻找反例，指出隐含的代价和例外。','Find counterexamples, hidden costs and exceptions.')),
      preset(3,L('评议人','Reviewer'),L('比较双方的证据，提出可检验的折中方案。','Compare the evidence and suggest testable compromises.')),
      preset(5,L('实践者','Practitioner'),L('用具体场景检验每种观点。','Test each view in practical settings.')),
      preset(2,L('研究者','Researcher'),L('区分事实、假设与价值判断。','Separate facts, assumptions and value judgments.')),
      preset(7,L('观察员','Observer'),L('补充尚未被代表的人群和观点。','Identify perspectives and groups still missing.'))
    ],[
      preset(5,L('实践者','Practitioner'),L('从一线场景出发，给出可执行的做法。','Offer practical actions based on real use cases.')),
      preset(2,L('研究者','Researcher'),L('检验证据来源，主动指出不确定性和反例。','Question sources and identify counterexamples.')),
      preset(7,L('策略顾问','Strategist'),L('衡量备选方案的成本和收益，提出行动建议。','Compare alternatives and identify next steps.')),
      preset(1,L('用户代表','User advocate'),L('关注使用者的需要和实际障碍。','Focus on user needs and friction.')),
      preset(6,L('独立评审','Reviewer'),L('指出关键假设和容易被忽略的风险。','Challenge assumptions and identify risks.')),
      preset(3,L('设计师','Designer'),L('提出新选择，设计低成本的验证方案。','Create alternatives and low-cost tests.'))
    ]
  ];
  const cohort = ref(0);
  const assigned = ref(false);
  const editor = ref(null);
  const prepared = ref(false);
  const custom = ref([]);
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey)||'[]');
    if (Array.isArray(saved)) custom.value = saved.filter(p=>p?.name && p.role_prompt);
  } catch { /* Ignore unreadable role data. */ }

  const people = computed(()=>[leader.value,...guests.value].filter(Boolean));
  const library = computed(()=>[...hosts,...packs[cohort.value],...custom.value]);
  const hasRole = p=>people.value.some(a=>a.name===p.name && a.role_prompt===p.role_prompt);
  const who = (p)=> p?.is_leader ? L('主持人','Host') : p?.role || library.value.find(a=>a.role_prompt===p?.role_prompt)?.role || L('嘉宾','Guest');
  function identity(role, existing) {
    const agent = {...role, id:role.is_leader ? 'host' : 'guest_'+crypto.randomUUID()};
    const index = existing ? modelIndexFor(existing) : models.value.length===1 ? 0 : -1;
    setModel(agent,index,existing?existing.autoProfile:models.value.length===1);
    return agent;
  }
  function setModel(agent,index,automatic=false){
    ModelProfiles.assign(agent,models.value[index]);
    agent.autoProfile=automatic;
  }
  function allModels(index) {
    if(models.value[index]) people.value.forEach(a=>setModel(a,index));
  }
  function distributeModels() {
    if(models.value.length)people.value.forEach((a,i)=>setModel(a,i%models.value.length));
  }
  function infer() {
    const q=topic.value.trim();
    const i=samples.findIndex(row=>row[2]===q);
    if(i>=0)return i;
    if(/商业|市场|创业|产品|定价|盈利|营销|运营|business|price|market|product/i.test(q))return 1;
    if(/教育|教学|课|学生|师训|teacher|learning|school/i.test(q))return 0;
    if(/辩论|是否|应该|利弊|should|debate/i.test(q))return 2;
    return 3;
  }
  function recommend(group=infer()){
    const previous=guests.value;
    cohort.value=group;
    assigned.value=false;
    leader.value=identity(hosts[0],leader.value);
    guests.value=packs[group].slice(0,3).map((p,i)=>identity(p,previous[i]));
    prepared.value=true;
  }
  // A replay has no connections. Reuse only real seat choices from the user's draft.
  function useExample(example, previous) {
    const panel = example.panel.map(({face, name, role, description}, i) => {
      const person = {...preset(face, role, description, i === 0), name};
      return identity(person, i === 0 ? previous?.leader : previous?.members?.[i - 1]);
    });
    cohort.value = example.cohort;
    assigned.value = false;
    leader.value = panel[0];
    guests.value = panel.slice(1);
    prepared.value = true;
  }
  function shuffle(){
    assigned.value=!assigned.value;
    const start=assigned.value ? 3 : 0;
    const previous=guests.value;
    guests.value=packs[cohort.value].slice(start,start+3).map((p,i)=>identity(p,previous[i]));
  }
  function edit(agent=null,asHost=false) {
    editor.value={
      original:agent?.id, name:agent?.name||'', role:agent?.role||'', description:agent?.description||'',
      is_leader:agent?.is_leader??asHost, role_prompt:agent?.role_prompt||'',
      face:agent?portraitIndex(agent):-1, color:agent?.color||colors[1],
      index:agent?modelIndexFor(agent):(models.value.length===1?0:-1), remember:false
    };
  }
  function choose(p) {
    if(!prepared.value && !leader.value)recommend(cohort.value);
    if(p.is_leader)leader.value=identity(p,leader.value);
    else {
      const pos=guests.value.findIndex(g=>g.name===p.name);
      if(pos!==-1) guests.value.splice(pos,1,identity(p,guests.value[pos]));
      else guests.value.push(identity(p));
    }
    prepared.value=true;
    editor.value=null;
  }
  function save(){
    const f=editor.value;
    if(!f.name.trim()||!f.role_prompt.trim())return;
    if(people.value.some(a=>a.id!==f.original&&a.name===f.name.trim())){
      alert(L('请给每位成员使用不同的名字。','Choose a distinct name for each participant.'));return;
    }
    const p={name:f.name.trim(),is_leader:f.is_leader,role_prompt:f.role_prompt.trim(),
      role:f.role.trim(),face:f.face,color:f.color};
    if(f.remember){
      custom.value=custom.value.filter(a=>a.name!==p.name);
      custom.value.push({...p,custom:true});
      localStorage.setItem(storageKey,JSON.stringify(custom.value));
    }
    const agent=identity(p);
    setModel(agent,f.index);
    if(f.is_leader)leader.value=agent;
    else {
      const i=guests.value.findIndex(g=>g.id===f.original);
      if(i<0)guests.value.push(agent);else guests.value.splice(i,1,agent);
    }
    prepared.value=true;
    editor.value=null;
  }
  function remove(){
    const id=editor.value.original;
    if(editor.value.is_leader)leader.value=null;else guests.value=guests.value.filter(a=>a.id!==id);
    editor.value=null;
  }
  function forget(person){
    if(!confirm(L('从角色库移除该角色？不会影响已有会谈。','Remove this saved role? Meetings will not change.')))return;
    custom.value=custom.value.filter(a=>a!==person);
    localStorage.setItem(storageKey,JSON.stringify(custom.value));
  }
  return reactive({samples,library,people,colors,cohort,prepared,hasRole,who,allModels,distributeModels,editor,edit,save,choose,remove,forget,recommend,useExample,shuffle,setModel,infer});
}
