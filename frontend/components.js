// The SVG data here is static. User and model text always goes through Vue text nodes.
const RoomIcon = (() => {
  const shapes = {
    coffee:'M3 9h14v5a6 6 0 0 1-6 6H9a6 6 0 0 1-6-6V9Zm14 1h2a3 3 0 0 1 0 6h-2M6 2v3m4-3v3m4-3v3',
    'arrow-right':'M4 12h16m-6-6 6 6-6 6', 'arrow-left':'M20 12H4m6-6-6 6 6 6',
    'arrow-up':'M12 20V4M5 11l7-7 7 7', 'arrow-down':'M12 4v16M5 13l7 7 7-7',
    'chevron-right':'M9 5l7 7-7 7','chevron-down':'M5 9l7 7 7-7',external:'M5 19 19 5M6 5h13v13',
    x:'M5 5l14 14M5 19 19 5', plus:'M5 12h14M12 5v14', check:'M4 13l5 5L20 6',
    edit:'M12 5H5q-2 0-2 2v12q0 2 2 2h12q2 0 2-2v-6M18 3q1.4-1.5 3 0l.5.5q1.5 1.5 0 3L12 16l-4 1 1-4Z',
    paperclip:'M20 11 11 20A6 6 0 0 1 2.5 11.5L11 3a4.2 4.2 0 0 1 6 6l-8.2 8.2a2.2 2.2 0 1 1-3.1-3.1L13 6.8',
    book:'M12 6Q6 3 2 5v15q5-2 10 0 5-2 10 0V5q-5-2-10 1v14',
    case:'M4 7h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V9q0-2 2-2Zm4 0V5q0-2 2-2h4q2 0 2 2v2M2 12q10 4 20 0M12 12v3',
    chat:'M5 3h11q2 0 2 2v7q0 2-2 2H7l-4 4V5q0-2 2-2ZM10 17h7l4 4V9',
    page:'M6 3h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6V3ZM3 7h4m-4 5h4m-4 5h4m4-9h5m-5 4h5m-5 4h3',
    users:'M13 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM2 20a7 6 0 0 1 14 0M16 4a4 4 0 0 1 0 8m2 3q4 1 4 5',
    history:'M3 4v6h6M3 10a9 9 0 1 1 1 7M12 7v6l4 2',
    slider:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0ZM18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0Z',
    shuffle:'M3 11a9 9 0 0 1 15-6l3 3m0-5v5h-5M21 13a9 9 0 0 1-15 6l-3-3m0 5v-5h5',
    bookmark:'M7 3h10q2 0 2 2v16l-7-5-7 5V5q0-2 2-2Z',
    reply:'M10 6l-6 6 6 6M4 12h11q5 0 5 5v2',
    pause:'M6 4h4v16H6zM14 4h4v16h-4z',play:'M6 3v18l14-9Z',skip:'M4 5v14l12-7ZM20 5v14',
    panel:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM15 4v16',
    copy:'M10 9h9q2 0 2 2v8q0 2-2 2h-9q-2 0-2-2v-8q0-2 2-2ZM4 15H3V4q0-1 2-1h10v2',
    trash:'M3 6h18M9 6V3h6v3M6 7l1 14h10l1-14M10 10v7m4-7v7',
    save:'M12 2v14m-6-6 6 6 6-6M3 16v5h18v-5',
    split:'M12 21v-6L4 4m0 6V4h6m4 7 6-7m-6 0h6v6',
    light:'M9 17v-1a7.2 7.2 0 1 1 6 0v1ZM10 21h4',
    file:'M6 3h8l5 5v13H5V3h1Zm7 0v6h6M9 13h6m-6 4h4',
    more:'M5 12h.3m6.6 0h.3m6.6 0h.3'
  };
  return {props:['name'],setup(p) {
    return () => Vue.h('svg', {class:['ico','ico-'+p.name],viewBox:'0 0 24 24',fill:'none',
      stroke:'currentColor','stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'},
      [Vue.h('path',{d:shapes[p.name]})]);
  }};
})();

// Stable avatar mapping also works for old meetings that only stored a name.
const rolePortraits = {
  '苏禾':0,'林知夏':1,'陈砚':2,'周遥':3,'陆川':4,'程言':5,'许清':6,'宋明月':7
};
function portraitIndex(person) {
  return person?.face ?? rolePortraits[person?.name] ?? -1;
}
const Portrait = {
  props:['person'],
  setup(props) {
    return () => {
      const a=props.person,src=RoundtableArt.faces[portraitIndex(a)];
      if(src)return Vue.h('img',{class:'mc-avatar',src,alt:'',draggable:false});
      return Vue.h('span',{class:'mc-avatar initials',style:{'--badge':a?.color||'#557e69'},'aria-hidden':true},Array.from(a?.name||'?').slice(0,2).join(''));
    };
  }
};
const RoomTable = {
  components:{Portrait}, props:['people','selected','speaker','interactive','label','host'], emits:['choose'],
  setup(){return {tableImage:RoundtableArt.table}},
  template:`<div class="seating" :class="{compact:people.length>4}" role="group" :aria-label="label">
    <img v-if="people.length<=4" :src="tableImage" alt="" class="table-art">
    <div class="chairs" :class="'count-'+people.length">
      <button v-for="(p,i) in people" :key="p.id" type="button" :class="['mc-spot',{'mc-picked':p.id===selected}]"
        :disabled="!interactive || (p.is_leader && interactive==='guest')" :title="p.name" @click="$emit('choose',p)">
        <portrait :person="p"></portrait>
        <span class="mc-seatname"><span>{{p.name}}</span><small v-if="p.is_leader">{{ host }}</small>
          <span class="mc-bars" v-if="p.id===speaker" aria-hidden="true"><i v-for="n in 5" :key="n"></i></span>
        </span>
      </button>
    </div>
  </div>`
};
