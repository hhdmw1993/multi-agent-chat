// Shared artwork for the room, portraits and opening illustration.
const RoundtableArt = (() => {
  const members = [
    {tint:'#e6d8ba', jacket:'#f9f3e3'},
    {tint:'#cddfd2', jacket:'#487461'},
    {tint:'#cfdbe5', jacket:'#58768a'},
    {tint:'#f0d3be', jacket:'#b86d47'}
  ];
  function studio(canvas,scale){
    const c=canvas.getContext('2d');
    c.scale(scale,scale);
    c.lineCap='round';c.lineJoin='round';
    function paint(p,fill,line,w=1){
      if(fill){c.fillStyle=fill;c.fill(p)}
      if(line){c.strokeStyle=line;c.lineWidth=w;c.stroke(p)}
    }
    const path=(d,fill,line,w)=>paint(new Path2D(d),fill,line,w);
    const mark=(d,line,w)=>path(d,null,line,w);
    function oval(x,y,rx,ry,fill,line,w,rot=0){
      const p=new Path2D();p.ellipse(x,y,rx,ry,rot,0,2*Math.PI);paint(p,fill,line,w)
    }
    return {c,path,mark,oval};
  }
  function drawPortrait(el,i,bare=false,alt=null){
    const {c,path,mark,oval}=studio(el,2);
    const tone=alt||members[i],ink='#252c2a',skin='#f8e5c9',shade='#dca88c',white='#fff9eb',hair=i===3?'#382e29':'#28312e';
    const outline=(d,f,w=1.65)=>path(d,f,ink,w),line=(d,w=1.5)=>mark(d,ink,w);
    if(!bare){c.fillStyle=tone.tint;c.fillRect(0,0,96,96)}
    if(i===2||i===3){c.translate(96,0);c.scale(-1,1)}
    if(i===0){
      outline('M24 67Q18 67 17 61C24 61 16 46 21 31Q24 13 42 12C52 8 68 15 72 28C77 42 66 53 78 60Q76 65 70 66L73 67Q51 80 24 67Z',hair);
      mark('M31 22 Q21 32 26 52 Q27 64 21 63 M34 20 Q26 32 28 44 M64 23 Q72 30 69 44','#627068',1)
    }
    if(i===1){
      outline('M36 22C29-1 6 10 15 26C13 30 18 33 25 34L31 31Z',hair);
      mark('M19 25Q17 16 25 14 M21 26Q20 20 27 18','#7e877c',1.25);
      outline('M41 15C25 14 15 28 18 43Q20 56 33 63L46 63L63 39L71 37Q71 17 55 14Z',hair);
      line('M19 52Q15 42 20 38 M13 18Q13 8 26 9',1.1)
    }
    if(i===2||i===3){
      outline('M41 14Q17 17 20 41Q20 54 32 64L45 60L66 33L69 27Z',hair)
    }
    outline('M6 103 Q9 82 25 77L39 69L59 69L76 79Q87 83 91 104Z',tone.jacket);
    outline('M36 53Q39 70 32 73L49 88L60 75Q55 72 57 59Z',skin);
    path('M38 59L56 64L56 70Q48 72 38 64Z',shade);
    if(i===0||i===2){
      outline('M32 70L49 81L58 70L68 75L61 88L51 83L48 102L44 102L47 83L37 89L27 75Z',white,1.4);
      line('M32 78L38 84M62 77L59 83M24 92L23 99M74 89L78 98',1.1);
      oval(50.5,92,1,1,ink)
    }else if(i===1){
      outline('M27 73L36 68Q45 80 57 70L62 76Q46 91 27 73Z',white,1.5);
      line('M18 86L21 94M30 82Q46 93 63 80M73 85L76 94',1.3);
      mark('M33 85Q48 94 63 83',white,.85)
    }else{
      outline('M33 69Q48 73 58 68L61 80Q45 87 31 78Z','#34312b');
      path('M32 79Q45 83 60 80L57 99L43 101Z','#34312b');
      line('M31 72L21 80L31 83L26 87L36 99M60 71L71 82L64 84L68 88L61 97',1.5)
    }
    outline('M33 45Q32 24 49 22C60 21 67 28 68 39L68 44Q69 48 72 50Q74 52 68 53C67 65 61 68 54 68Q41 66 35 57Q27 58 26 50Q25 43 33 45Z',skin);
    path('M39 56Q46 65 58 67C50 67 42 65 37 59Z',shade);
    line('M29 49Q33 48 33 53 M59 48L60 52L58 53',1.15);
    oval(50,46,1.65,2.1,ink);
    oval(64,45,1.45,1.94,ink);
    line('M45 40Q49 37 54 40M61 39Q64 37 66 39',i===2?2.1:1.55);
    if(i!==2)line('M54 58Q58 61 62 57',1.6);
    else line('M55 58Q59 60 62 57.5',1.35);
    if(i===0||i===1){
      oval(44,53,4.4,2,'#ecb196',null,0,-.1);
      oval(32,57,2.2,2.2,white,ink,1.1);
      line('M47 45L50 44M62 44L65 43',1.1)
    }
    if(i===0){
      outline('M31 44Q23 36 34 22Q58 5 69 29L72 41Q64 36 60 29L60 35Q53 32 51 26Q49 34 39 38L34 46Z',hair);
      mark('M31 36Q36 21 48 20M36 32Q41 25 45 24M58 22Q63 24 65 29','#747b70',1)
    }else if(i===1){
      outline('M32 44L29 40L28 29Q32 12 52 13Q68 15 70 36Q58 33 53 24Q50 33 35 38L35 46Z',hair);
      mark('M23 35Q26 17 47 16M25 37Q35 33 43 25M58 20Q66 24 67 30','#64726b',1.15);
      line('M39 35Q41 45 37 48 M51 26Q44 34 40 34',1)
    }else if(i===2){
      outline('M28 44Q17 43 20 35Q12 28 24 24Q21 16 32 16Q37 8 45 12Q52 5 60 13Q70 11 70 20Q80 25 71 32Q63 36 56 28Q49 34 42 30Q38 36 34 36L34 46Z',hair);
      mark('M25 31Q21 25 30 24M33 21Q36 14 43 18M48 18Q53 12 59 19M59 24Q67 27 66 21','#6c7873',1.45);
      line('M33 45L42 46M56 46L59 45',1.6);
      oval(49,46.5,7.7,7.4,null,ink,1.75);oval(65,45.6,6.4,7,null,ink,1.7);
      line('M46 62L47 61 M49 64L50 62 M52 65L53 64 M57 65L58 64 M61 64L62 63',.85)
    }else{
      outline('M33 45Q21 46 21 36C13 31 20 20 28 19Q35 8 53 13Q61 14 69 9L68 15L76 13Q75 29 58 30L61 26Q54 32 40 30L36 45Z',hair);
      mark('M25 29Q26 21 41 20T65 17M26 34Q28 24 40 24M47 26Q62 25 68 20','#897266',1.2);
      line('M33 49L35 51M51 65L59 66',1)
    }
  }
  const art=members.map((m,i)=>{
    const el=document.createElement('canvas');el.width=el.height=192;drawPortrait(el,i);return el
  });
  function drawTable(surface){
    const {c,path,oval,mark}=studio(surface,3);
    const edge='#5b5944',thin='#938569',sheet='#fffbee',deep='#466353';
    let seed=71;
    const rand=()=>{seed=(seed*16807)%2147483647;return seed/2147483647};
    oval(144,126,85,46,'#68562d12');
    oval(144,123,82,45,'#5342201f');
    path('M62 114A82 44 0 0 0 226 114L226 121A82 44 0 0 1 62 121Z','#cbb58d',edge,1.05);
    for(let a=.07;a<3.09;a+=.042){
      const x=144+82*Math.cos(a),y=115+44*Math.sin(a);
      mark('M'+x+' '+y+'l-1.8 5','#95805e',.67)
    }
    oval(144,114,82,44,'#e9dabb',edge,1.2);
    c.save();c.beginPath();c.ellipse(144,114,81,43,0,0,Math.PI*2);c.clip();
    for(let i=0;i<370;i++){
      const x=63+rand()*164,y=70+rand()*88,w=rand()*22,h=rand()*2-1;
      c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(x+w*.6,y+h,x+w,y+h*.6);
      c.strokeStyle=i%3?'#88714426':'#fffdec70';c.lineWidth=.25+rand()*.55;c.stroke()
    }
    c.restore();
    oval(144,114,78.7,41.3,null,'#a79067',.54);
    function note(x,y,r,size=1,col='#8f6649'){
      c.save();c.translate(x,y);c.rotate(r);c.scale(size,size);
      path('M-12 -7L9 -8L13 6L-9 9Z','#7e653c44');
      path('M-13 -9L9 -9L12 6L-11 7Z',col,edge,.85);
      path('M-11 -10L8 -10L11 4L-10 5Z',sheet,edge,.77);
      mark('M-8 -7L4 -7M-7 -4L7 -4M-7 -2L3 -2M-6 1L5 1',thin,.6);
      mark('M-10 -9L-9 5',col,.8);c.restore()
    }
    function cup(x,y,s=1){
      c.save();c.translate(x,y);c.scale(s,s);
      oval(1,4.5,9.5,4.7,'#987e5044');
      oval(0,3,8.6,4.2,sheet,thin,.8);
      oval(6,-.2,3.3,2.7,null,edge,.96);
      path('M-5.8 -3L-4.6 2.3Q0 6 4.6 2.3L5.8 -3Z','#fffdef',edge,.9);
      oval(0,-3,5.8,3.2,sheet,edge,.9);oval(0,-2.6,4.6,2.15,'#765139');
      mark('M-3.5 -2.4Q-1 -4 1 -3.8','#ebca94',.68);c.restore()
    }
    note(107,96,-.4,.92,deep);note(186,127,.48,1.05,'#ae754d');
    note(116,140,.22,.84,deep);cup(88,121,.87);cup(188,99,.92);
    path('M156 87L164 82L170 88L161 94Z','#ffefb5',thin,.6);
    mark('M154 139L171 130',edge,2.5);mark('M154 138.6L170 130.2','#f0bd72',1.25);
    mark('M123 107L116 96',deep,2);mark('M121 105L115 96','#f7f3d1',.48);
    oval(143,122,15,5.5,'#a1845344');
    path('M135 109L137 121Q144 126 151 121L153 109Z','#f5eddc',edge,.96);
    mark('M138 114L139 119M141 115L141.5 120',thin,.65);
    oval(144,109,9,4,'#e7d3aa',edge,.95);oval(144,109,7.4,2.8,'#695c3c');
    function leaf(x,y,dx,dy,tint){
      c.save();c.translate(x,y);c.rotate(Math.atan2(dy,dx));
      const len=Math.hypot(dx,dy);
      c.scale(len/13,1);
      path('M0 0Q5 -7 13 0Q6 5 0 0Z',tint,deep,.72);
      mark('M-2 0L9 -0.4','#abc09a',.47);
      c.restore()
    }
    mark('M144 110Q151 95 154 93M144 111Q136 92 128 93M143 109Q146 93 143 89M142 108L130 101',deep,1);
    leaf(137,102,-14,-4,'#8ea17a');leaf(140,105,-6,-14,'#4e7259');
    leaf(143,99,2,-15,'#779568');leaf(138,96,-11,-6,'#6c8d65');
    leaf(148,102,12,-10,'#718f63');leaf(145,104,3,-12,'#3e654d');
    leaf(145,109,14,-8,'#87a178');leaf(144,108,-13,-4,'#567454')
  }
  function welcomeArt(surface){
    const {c,path,oval,mark}=studio(surface,3);
    const ink='#29332c',paper='#fffaea',green='#487461',orange='#b86d47',blue='#58768a',skin='#f8e5c9';
    const fill=(d,b,w=1.42)=>path(d,b,ink,w),line=(d,w=1.19)=>mark(d,ink,w);
    let seed=151;
    const random=()=>((seed=seed*16807%2147483647)/2147483647);
    function speaker(i,x,y,w){
      const el=document.createElement('canvas');el.width=el.height=192;
      drawPortrait(el,i,true);c.drawImage(el,x,y,w,w)
    }
    function leaf(x,y,dx,dy,col){
      c.save();c.translate(x,y);c.rotate(Math.atan2(dy,dx));c.scale(Math.hypot(dx,dy)/29,1);
      fill('M0 0Q10 -12 29 0Q10 11 0 0Z',col,.96);mark('M0 0Q8 -2 23 -.4',paper,.75);c.restore()
    }
    function tea(x,y,clr){
      c.save();c.translate(x,y);
      oval(1,5,13,4,'#80634044');
      oval(8,-2,5,4,null,ink,1.6);
      fill('M-8 -8L-7 3Q0 7 7 3L8 -8Z',clr,1.3);
      oval(0,-8,8,2.5,paper,ink,1.3);oval(0,-7.6,6,1.4,'#885537');
      mark('M-5 -4L-4 1',paper,1);c.restore()
    }
    function notebook(x,y,rot){
      c.save();c.translate(x,y);c.rotate(rot);
      fill('M-17 -6Q-11 -9 0 -6Q11 -10 18 -6L22 6Q16 4 0 9Q-10 6 -21 8Z',green,1);
      fill('M-16 -8Q-11 -10 0 -7Q10 -11 17 -8L21 4Q12 3 0 7Q-14 4 -19 6Z',paper,1.15);
      line('M0 -7V7M-13 -4L-4 -3M-14 -1L-4 0M-14 2L-7 3M4 -4L13 -5M4 -1L15 -2M4 2L11 1',.75);c.restore()
    }
    path('M38 142C28 108 47 69 86 65C116 63 111 7 174 7C215 7 220 34 260 28C318 16 352 86 326 135Z','#e6ebdb');
    oval(245,53,24,24,'#ebba85');
    path('M55 102Q104 39 151 77T237 78Q268 47 294 68T341 82L338 125H65Z','#c3d4bf');
    path('M81 109Q121 86 160 96T256 85Q279 68 330 77L341 130Z','#9bb19c');
    mark('M215 44L246 44Q255 38 264 40Q272 33 282 41L302 41M266 48L319 48','#fffdee',1.75);
    line('M318 33Q324 30 328 34Q330 29 335 29M290 17Q292 15 297 18Q300 14 303 15',1.1);
    for(let i=0;i<600;i++){
      const x=48+random()*271,y=20+random()*104;
      if(y>49&&Math.hypot((x-180)/1.9,y-98)<82)oval(x,y,random()*.7,.37,'#455c3840')
    }
    line('M324 141Q328 87 358 53M334 101Q346 84 370 81M326 122Q327 96 310 76M324 134Q341 103 362 108',1.5);
    leaf(352,63,11,-24,green);leaf(342,78,-2,-26,'#809975');leaf(345,90,27,-11,'#87a16f');leaf(332,107,23,-12,'#396451');
    leaf(328,122,20,-18,'#92a872');leaf(327,134,23,-10,'#6a8b62');leaf(320,93,-7,-28,'#658562');leaf(345,112,26,-5,'#507452');leaf(338,84,-13,-18,green);
    line('M39 131Q45 98 19 73M38 108Q33 91 52 81');
    leaf(31,90,-19,-17,'#638864');leaf(39,101,17,-21,green);leaf(40,115,-20,-15,'#91aa7c');leaf(34,96,-6,-27,'#829769');
    fill('M21 119Q35 116 52 119L47 149Q39 153 28 149Z','#c78658');
    line('M22 124Q34 129 51 124M27 133L30 144M31 135L33 146',1);
    fill('M312 130L345 130L341 157L318 157Z','#ede2ca');
    line('M314 135L343 135M318 141L320 151M322 141L324 152',1);
    fill('M132 132Q133 71 157 68L213 69Q229 71 232 127Z','#a18d70');
    speaker(2,139,10,89);
    fill('M163 79Q149 75 143 91L134 128H224Q221 88 204 81L199 83L200 86L169 88Z',blue);
    path('M158 75L203 74L201 88L165 91Z',blue);speaker(2,139,10,89);
    fill('M152 89Q152 107 170 110L191 111L190 125L145 123Q134 117 144 97',blue);
    fill('M188 109Q199 103 205 109L210 117Q200 121 189 119Z',skin);
    fill('M211 86Q218 89 222 104L219 112L210 114L198 84',blue);
    line('M179 94L179 104M183 96L184 97M194 75L204 84M196 104L200 97',1.2);
    fill('M85 50C51 48 48 17 85 15C120 12 126 44 100 48L104 58L90 50Z',paper,1.4);
    [75,86,97].forEach(x=>oval(x,33,2.4,2.4,ink));
    fill('M228 29Q222 15 235 10Q249 5 262 12Q278 25 259 33Q249 37 241 34L229 41L232 32Z','#729478',1.24);
    mark('M237 19L257 19M237 25L249 25',paper,1.7);
    line('M121 56L132 60M124 45L134 53M135 43L139 50',1.6);
    fill('M56 159Q47 115 65 108L92 103L117 149L108 166Z','#b19972');
    fill('M257 163L270 111L298 102Q322 98 321 120L310 164Z','#9c8463');
    speaker(1,50,51,92);
    fill('M75 120Q57 129 59 166H132L119 121L116 119L84 129Z',green);
    path('M72 121L86 124L100 130L117 120L128 154L65 156Z',green);
    speaker(1,50,51,92);
    speaker(3,226,44,93);
    fill('M254 112L245 118L232 165L311 169Q314 124 296 116L285 111Z',orange);
    path('M239 154L246 125L261 120L289 118L301 143L302 158Z',orange);
    speaker(3,226,44,93);
    fill('M54 172C42 95 337 95 327 172Z','#e8cf9f',1.55);
    c.save();c.clip(new Path2D('M54 172C42 95 337 95 327 172Z'));
    for(let i=0;i<155;i++){
      const x=48+random()*280,y=111+random()*60;
      mark('M'+x+' '+y+'q10 2 '+(11+random()*21)+' 0',i%2?'#8458214d':'#fffffc8c',.7)
    }c.restore();
    fill('M65 131Q71 124 76 123Q90 134 110 119Q123 117 133 134L145 107L159 112Q147 150 137 149Q129 151 118 142L116 147L81 153L66 141',green);
    line('M110 122L117 139M132 134L129 139M73 125L78 126M106 126L102 127M94 131Q104 129 109 125',1.05);
    fill('M146 108Q137 100 137 96Q137 94 140 96L144 98L140 87Q140 83 143 85L149 95L149 81Q151 78 153 81L153 94L157 84Q160 81 161 85L157 97L163 93Q168 91 166 96L157 112Z',skin,1.24);
    line('M145 100Q150 101 151 106M154 100L158 98M144 111L156 116',1);
    fill('M74 132Q62 137 72 155Q82 167 124 153L121 141L94 143L91 133',green);
    fill('M121 142Q132 135 139 138L144 145L142 148L127 151L123 152Z',skin);
    line('M114 143L117 153M82 138L86 143M127 146L138 143',1.1);
    path('M237 121Q249 112 256 113L276 114L291 119L301 129L296 143L241 144Z',orange);
    path('M254 112Q266 115 277 111L272 144L257 145Z','#34312b');
    line('M254 112L245 120L251 122L247 125L258 137M278 112L286 121L279 122L282 125L274 137M249 138L248 128',1.2);
    fill('M297 125Q318 131 302 151Q286 157 254 151L256 138L279 138L279 128',orange);
    fill('M256 138Q244 130 237 135L230 141Q230 144 234 143L240 141Q237 145 245 147L255 148Z',skin);
    line('M263 139L261 151M280 138L289 140M298 149L301 146M246 127L240 141',1.5);
    fill('M250 117L241 112L233 97L222 101L226 120L237 135Q245 136 252 129L251 126',orange);
    fill('M222 103L216 93L211 85Q210 81 214 83L218 88Q214 72 219 72L224 84L229 83L234 90L232 102Z',skin);
    line('M219 91L224 94L228 93M225 85L229 90M227 109L234 107',1.06);
    notebook(206,148,-.19);tea(166,143,'#faf5df');tea(199,126,'#f8f1d9');
    fill('M306 146L347 150L343 156L303 154Z',paper);
    fill('M302 154L342 157L345 164L297 161Z',green);
    fill('M308 139L341 142L347 150L306 146Z','#b87249');
    fill('M309 139L347 141L346 147L305 144Z',paper);
    line('M309 142L338 144M315 150L333 152M304 158L339 160',.8);
    mark('M148 162L176 155',ink,3);mark('M151 161L171 156','#e6b06b',1.35);
    mark('M215 73L211 67M221 72L222 64M227 74L232 69',ink,1.3)
  }
  const reuse=[[2,'#dcd8bd','#71664f'],[3,'#d1dfd3','#617b69'],[0,'#d5dfef','#567493'],[1,'#ead6c2','#b97058']];
  reuse.forEach(([id,tint,jacket])=>{
    const tmp=document.createElement('canvas');tmp.width=tmp.height=192;
    drawPortrait(tmp,id,false,{tint,jacket});
    const reversed=document.createElement('canvas');reversed.width=reversed.height=192;
    const cx=reversed.getContext('2d');cx.translate(192,0);cx.scale(-1,1);cx.drawImage(tmp,0,0);art.push(reversed)
  });

  function image(draw, w, h) {
    const canvas = document.createElement('canvas');
    canvas.width = w * 3;
    canvas.height = h * 3;
    draw(canvas);
    return canvas.toDataURL();
  }
  return {
    faces: art.map(c => c.toDataURL()),
    scene: image(welcomeArt, 380, 168),
    table: image(drawTable, 288, 232)
  };
})();
